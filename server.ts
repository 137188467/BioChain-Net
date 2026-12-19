/**
 * BioChain-Net Visualization & Live Inference Server (Node.js / Express port of src/ui/server.py).
 * Listens on 0.0.0.0:3000 for AI Studio preview compatibility.
 */

import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";
import express from "express";
import { BioChainRuntime } from "./server/runtime.ts";
import {
  V2_SANDBOX_PRESETS,
  analyzeSandboxInput,
  buildArchitectureReport,
  getMilestoneOverview,
  runComplianceAudit,
} from "./server/v2Audit.ts";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = __dirname;
const DASHBOARD_PATH = path.join(ROOT, "public", "dashboard.html");
const PROGRESS_PATH = path.join(ROOT, "data", "training_progress.json");
const LAST_TRAINING_PATH = path.join(ROOT, "data", "last_training.json");
const ACTIVE_CHECKPOINT_PATH = path.join(ROOT, "checkpoints", "sft_v4_small.pt");
const ACTIVE_EVAL_MANIFEST_PATH = path.join(ROOT, "data", "v2_active_eval.json");

const PORT = Number(process.env.PORT || 3000);
const HOST = process.env.HOST || "0.0.0.0";

const app = express();
app.use(express.json({ limit: "1mb" }));

// CORS header matching original src/ui/server.py
app.use((_req, res, next) => {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  next();
});

const runtime = new BioChainRuntime();

type ActiveEvalManifest = {
  report_path: string;
  checkpoint: string;
  ckpt_sha256: string;
  created_at: number;
};

type V2EvalReport = {
  ckpt_sha256: string;
  arch_hash: string;
  samples: number;
  field_accuracy: number;
  exact_match: number;
  mean_latency_ms: number;
  results?: unknown[];
};

function currentV2EvalPayload() {
  const currentHash = fs.existsSync(ACTIVE_CHECKPOINT_PATH)
    ? createHash("sha256").update(fs.readFileSync(ACTIVE_CHECKPOINT_PATH)).digest("hex")
    : null;
  const binding: Record<string, unknown> = {
    status: "stale",
    current_checkpoint: "checkpoints/sft_v4_small.pt",
    current_checkpoint_sha256: currentHash,
    report_checkpoint_sha256: null,
    reason: "当前权重尚未生成逐样本 V2 评测报告",
  };
  if (currentHash && fs.existsSync(ACTIVE_EVAL_MANIFEST_PATH)) {
    try {
      const manifest = JSON.parse(fs.readFileSync(ACTIVE_EVAL_MANIFEST_PATH, "utf-8")) as ActiveEvalManifest;
      const reportPath = path.resolve(ROOT, manifest.report_path);
      const report = JSON.parse(fs.readFileSync(reportPath, "utf-8")) as V2EvalReport;
      binding.report_checkpoint_sha256 = manifest.ckpt_sha256;
      binding.report_path = manifest.report_path;
      binding.generated_at = manifest.created_at;
      if (manifest.ckpt_sha256 === currentHash && report.ckpt_sha256 === currentHash && Array.isArray(report.results)) {
        return {
          summary: {
            total_samples: report.samples,
            field_accuracy: report.field_accuracy,
            exact_sample_rate: report.exact_match,
            ms_per_sample: report.mean_latency_ms,
          },
          results: report.results,
          binding: { ...binding, status: "current", reason: null },
        };
      }
      binding.reason = "活动报告与当前权重哈希不一致，或报告缺少逐样本结果";
    } catch {
      binding.reason = "活动评测清单或报告无法读取";
    }
  }
  return {
    summary: { total_samples: 0, field_accuracy: 0, exact_sample_rate: 0, ms_per_sample: 0 },
    results: [],
    binding,
  };
}

type ModelTier = "v2_small" | "v2_base";

interface TierWorkerState {
  proc: ChildProcessWithoutNullStreams | null;
  readyPromise: Promise<boolean> | null;
  pendingQueue: Array<{ resolve: (v: unknown) => void; reject: (e: Error) => void }>;
  meta: Record<string, unknown> | null;
}

// Persistent per-tier V2.0 pure-neural Python inference bridge (pre-warmed at startup)
class V2NeuralBridge {
  private workers: Record<ModelTier, TierWorkerState> = {
    v2_small: { proc: null, readyPromise: null, pendingQueue: [], meta: null },
    v2_base: { proc: null, readyPromise: null, pendingQueue: [], meta: null },
  };

  private resolvePython(): string {
    const pyWin = path.join(ROOT, ".venv", "Scripts", "python.exe");
    const pyUnix = path.join(ROOT, ".venv", "bin", "python");
    return fs.existsSync(pyWin) ? pyWin : fs.existsSync(pyUnix) ? pyUnix : "";
  }

  private resolveCheckpointForTier(tier: ModelTier): { python: string; config: string; ckpt: string; actualTier: ModelTier } | null {
    const python = this.resolvePython();
    if (!python) return null;

    const byTier: Record<ModelTier, Array<{ config: string; ckpt: string }>> = {
      v2_small: [
        { config: "configs/model_v4_small.yaml", ckpt: "checkpoints/sft_v4_small.pt" },
        { config: "configs/model_v3_small.yaml", ckpt: "checkpoints/sft_v3_small.pt" },
        { config: "configs/model_v2_small.yaml", ckpt: "checkpoints/sft_v2_small.pt" },
        { config: "configs/model_v2_small.yaml", ckpt: "checkpoints/sft_v2_small_commercial_spaced.pt" },
        { config: "configs/model_v2_small.yaml", ckpt: "checkpoints/sft_v2_small_commercial.pt" },
        { config: "configs/model_v2_small.yaml", ckpt: "checkpoints/multitask_v2_small.pt" },
        { config: "configs/model_v2_small.yaml", ckpt: "checkpoints/consolidated_v2_small.pt" },
      ],
      v2_base: [
        { config: "configs/model_v2_base.yaml", ckpt: "checkpoints/sft_v2_base.pt" },
        { config: "configs/model_v2_base.yaml", ckpt: "checkpoints/multitask_v2_base.pt" },
        { config: "configs/model_v2_base.yaml", ckpt: "checkpoints/consolidated_v2_base.pt" },
      ],
    };

    const order: ModelTier[] = tier === "v2_base" ? ["v2_base", "v2_small"] : ["v2_small", "v2_base"];
    for (const candidateTier of order) {
      for (const c of byTier[candidateTier]) {
        if (fs.existsSync(path.join(ROOT, c.ckpt))) {
          return { python, config: c.config, ckpt: c.ckpt, actualTier: candidateTier };
        }
      }
    }
    return null;
  }

  warmup(tier: ModelTier = "v2_small"): void {
    void this.ensureStarted(tier).then((ok) => {
      if (ok) {
        const meta = this.workers[tier].meta;
        console.log(
          `[V2NeuralBridge] ${tier} 预热就绪 (${String(meta?.checkpoint || "")}, ${String(meta?.device || "")}, ${String(meta?.dtype || "")})`
        );
      }
    });
  }

  private ensureStarted(tier: ModelTier): Promise<boolean> {
    const slot = this.workers[tier];
    if (slot.readyPromise) return slot.readyPromise;
    const target = this.resolveCheckpointForTier(tier);
    if (!target) return Promise.resolve(false);

    slot.readyPromise = new Promise<boolean>((resolve) => {
      const child = spawn(
        target.python,
        ["-u", "-m", "src.pipeline.infer_worker", "--config", target.config, "--checkpoint", target.ckpt],
        {
          cwd: ROOT,
          stdio: ["pipe", "pipe", "pipe"],
          env: { ...process.env, PYTHONUTF8: "1", PYTHONIOENCODING: "utf-8" },
        }
      );
      slot.proc = child;
      const rl = readline.createInterface({ input: child.stdout });
      child.stderr.on("data", (d) => console.error(`[v2 worker ${tier}]`, d.toString().trim()));
      let initialized = false;

      rl.on("line", (line) => {
        try {
          const msg = JSON.parse(line);
          if (!initialized && msg.ready) {
            initialized = true;
            slot.meta = { ...msg, tier: target.actualTier };
            resolve(true);
            return;
          }
          const waiter = slot.pendingQueue.shift();
          if (waiter) {
            if (msg.ok) waiter.resolve(msg.result);
            else waiter.reject(new Error(String(msg.error || "v2 infer error")));
          }
        } catch {
          // Ignore non-JSON startup lines
        }
      });

      child.on("exit", () => {
        slot.proc = null;
        slot.readyPromise = null;
        if (!initialized) resolve(false);
        while (slot.pendingQueue.length > 0) {
          slot.pendingQueue.shift()?.reject(new Error(`v2 worker (${tier}) exited`));
        }
      });
    });
    return slot.readyPromise;
  }

  async infer(
    text: string,
    task = "recipient_extraction",
    think = false,
    tier: ModelTier = "v2_base"
  ): Promise<Record<string, unknown> | null> {
    const ok = await this.ensureStarted(tier);
    const slot = this.workers[tier];
    if (!ok || !slot.proc) return null;
    return new Promise((resolve, reject) => {
      slot.pendingQueue.push({
        resolve: (v) => resolve({ ...(v as Record<string, unknown>), worker_meta: slot.meta }),
        reject,
      });
      slot.proc!.stdin.write(JSON.stringify({ text, task, think }) + "\n");
    });
  }
}

const v2Bridge = new V2NeuralBridge();

app.get(["/", "/index.html"], (_req, res) => {
  res.setHeader("Content-Type", "text/html; charset=utf-8");
  res.sendFile(DASHBOARD_PATH);
});

app.get("/results.json", (_req, res) => {
  res.setHeader("Cache-Control", "no-store");
  res.json(currentV2EvalPayload());
});

app.get("/api/health", (_req, res) => {
  res.json({ backend: runtime.backendSummary(), v2_workbench: true });
});

app.get("/api/network", (_req, res) => {
  res.json(runtime.networkSnapshot());
});

app.get("/api/v2/overview", (_req, res) => {
  res.json({
    ...getMilestoneOverview(ROOT),
    architectures: {
      v2_small: buildArchitectureReport(ROOT, "v2_small"),
      v2_base: buildArchitectureReport(ROOT, "v2_base"),
    },
    compliance: runComplianceAudit(ROOT),
  });
});

app.get("/api/v2/compliance", (_req, res) => {
  res.json(runComplianceAudit(ROOT));
});

app.get("/api/v2/architecture", (req, res) => {
  const tier = req.query.tier === "v2_base" ? "v2_base" : "v2_small";
  res.json(buildArchitectureReport(ROOT, tier));
});

app.get("/api/v2/presets", (_req, res) => {
  res.json({ presets: V2_SANDBOX_PRESETS });
});

app.post("/api/v2/infer", async (req, res) => {
  try {
    const body = req.body as { text?: unknown; task?: unknown; think?: unknown; tier?: unknown } | undefined;
    const text = typeof body?.text === "string" ? body.text : "";
    const task = typeof body?.task === "string" ? body.task : "recipient_extraction";
    const think = Boolean(body?.think);
    const tier: ModelTier = body?.tier === "v2_base" ? "v2_base" : "v2_small";
    const neuralOut = text.trim() ? await v2Bridge.infer(text, task, think, tier) : null;
    if (!neuralOut) {
      res.status(503).json({ error: "V2.0 pure-neural checkpoint or Python runtime not available" });
      return;
    }
    res.json({ source: "v2_pure_neural_live", tier, ...neuralOut });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    res.status(500).json({ error: message });
  }
});

app.post("/api/v2/sandbox", async (req, res) => {
  try {
    const body = req.body as { text?: unknown; tier?: unknown } | undefined;
    const text = typeof body?.text === "string" ? body.text : "";
    const tier: ModelTier = body?.tier === "v2_base" ? "v2_base" : "v2_small";
    const analysis = analyzeSandboxInput(text, tier);
    const neuralLive = text.trim() ? await v2Bridge.infer(text, "recipient_extraction", false, tier).catch(() => null) : null;
    const legacyReference = !neuralLive && text.trim() ? runtime.extractRecipient(text) : null;
    const workerMeta = (neuralLive?.worker_meta as Record<string, unknown> | undefined) || undefined;
    const latencyMs = typeof neuralLive?.latency_ms === "number" ? neuralLive.latency_ms : null;
    res.json({
      ...analysis,
      execution_mode: neuralLive ? "v2_pure_neural_live" : analysis.execution_mode,
      execution_notice: neuralLive
        ? `已连接本机 V2.0 纯神经检查点实时推理（零规则、零后处理，tier=${String(workerMeta?.tier || tier)}，arch_hash=${String(neuralLive.arch_hash || "").slice(0, 12)}）。`
        : analysis.execution_notice,
      reference_preview: neuralLive
        ? {
            source: "v2_pure_neural_live",
            tier: String(workerMeta?.tier || tier),
            checkpoint: String(workerMeta?.checkpoint || ""),
            latency_ms: latencyMs,
            fields: neuralLive.fields,
            thinking_mode: neuralLive.thinking_mode || "fast_direct",
            think_trace: neuralLive.think_trace || "",
            confidence: neuralLive.confidence,
            json_valid: neuralLive.json_valid,
            notes: [
              `V2.0 纯神经端到端实时生成（档位 ${String(workerMeta?.tier || tier)}，耗时 ${latencyMs ?? "--"}ms，置信度 ${neuralLive.confidence}，JSON 合法=${neuralLive.json_valid}，零规则清洗）。`,
            ],
          }
        : analysis.matched_preset
          ? {
              source: "v2_canonical_contract",
              fields: analysis.matched_preset.expected_json,
              thinking_mode: analysis.matched_preset.thinking_mode,
              think_trace: analysis.matched_preset.think_preview,
              notes: analysis.matched_preset.verification_notes,
            }
          : {
              source: "legacy_v1_reference_only",
              fields: legacyReference
                ? {
                    recipient_name: legacyReference.recipient_name,
                    phone: legacyReference.phone,
                    province: legacyReference.province,
                    city: legacyReference.city,
                    district: legacyReference.district,
                    street: legacyReference.street,
                    detail_address: legacyReference.detail_address,
                  }
                : null,
              thinking_mode: analysis.recommended_thinking_mode,
              think_trace: "",
              notes: [
                "当前为自由输入文本：下方仅展示旧版参考基线对照；V2.0 纯神经端到端权重将在本机完成 M2/M3 训练后接管推理。",
              ],
            },
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    res.status(500).json({ error: message });
  }
});

app.get("/api/training_progress", (_req, res) => {
  if (fs.existsSync(PROGRESS_PATH)) {
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.send(fs.readFileSync(PROGRESS_PATH, "utf-8"));
  } else {
    res.json({ running: false, phase: "idle" });
  }
});

app.get("/api/last_training", (_req, res) => {
  if (fs.existsSync(LAST_TRAINING_PATH)) {
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.send(fs.readFileSync(LAST_TRAINING_PATH, "utf-8"));
  } else {
    res.status(404).json({ error: "no last training" });
  }
});

app.post("/api/infer", (req, res) => {
  try {
    const body = req.body as { text?: unknown } | undefined;
    const text = typeof body?.text === "string" ? body.text : "";
    const result = runtime.extractRecipient(text);
    res.json(result);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    res.status(500).json({ error: message });
  }
});

app.listen(PORT, HOST, () => {
  console.log(`BioChain-Net V2.0 研发验证工作台运行中: http://${HOST}:${PORT}`);
  // Pre-warm primary V2-Small and secondary V2-Base inference workers in background
  v2Bridge.warmup("v2_small");
  v2Bridge.warmup("v2_base");
});
