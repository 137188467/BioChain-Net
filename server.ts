/**
 * BioChain-Net Visualization & Live Inference Server (Node.js / Express port of src/ui/server.py).
 * Listens on 0.0.0.0:3000 for AI Studio preview compatibility.
 */

import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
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

// Lazy persistent V2.0 pure-neural Python inference bridge (loads checkpoint once on demand)
class V2NeuralBridge {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private readyPromise: Promise<boolean> | null = null;
  private pendingQueue: Array<{ resolve: (v: unknown) => void; reject: (e: Error) => void }> = [];
  private meta: Record<string, unknown> | null = null;

  private resolveBestCheckpoint(): { python: string; config: string; ckpt: string } | null {
    const pyWin = path.join(ROOT, ".venv", "Scripts", "python.exe");
    const pyUnix = path.join(ROOT, ".venv", "bin", "python");
    const python = fs.existsSync(pyWin) ? pyWin : fs.existsSync(pyUnix) ? pyUnix : "";
    if (!python) return null;
    const candidates = [
      { config: "configs/model_v2_base.yaml", ckpt: "checkpoints/sft_v2_base.pt" },
      { config: "configs/model_v2_base.yaml", ckpt: "checkpoints/multitask_v2_base.pt" },
      { config: "configs/model_v2_small.yaml", ckpt: "checkpoints/sft_v2_small.pt" },
    ];
    for (const c of candidates) {
      if (fs.existsSync(path.join(ROOT, c.ckpt))) {
        return { python, config: c.config, ckpt: c.ckpt };
      }
    }
    return null;
  }

  private ensureStarted(): Promise<boolean> {
    if (this.readyPromise) return this.readyPromise;
    const target = this.resolveBestCheckpoint();
    if (!target) return Promise.resolve(false);

    this.readyPromise = new Promise<boolean>((resolve) => {
      const child = spawn(
        target.python,
        ["-u", "-m", "src.pipeline.infer_worker", "--config", target.config, "--checkpoint", target.ckpt],
        { cwd: ROOT, stdio: ["pipe", "pipe", "pipe"] }
      );
      this.proc = child;
      const rl = readline.createInterface({ input: child.stdout });
      let initialized = false;

      rl.on("line", (line) => {
        try {
          const msg = JSON.parse(line);
          if (!initialized && msg.ready) {
            initialized = true;
            this.meta = msg;
            resolve(true);
            return;
          }
          const waiter = this.pendingQueue.shift();
          if (waiter) {
            if (msg.ok) waiter.resolve(msg.result);
            else waiter.reject(new Error(String(msg.error || "v2 infer error")));
          }
        } catch {
          // Ignore non-JSON startup lines
        }
      });

      child.on("exit", () => {
        this.proc = null;
        this.readyPromise = null;
        if (!initialized) resolve(false);
        while (this.pendingQueue.length > 0) {
          this.pendingQueue.shift()?.reject(new Error("v2 worker exited"));
        }
      });
    });
    return this.readyPromise;
  }

  async infer(text: string, task = "recipient_extraction", think = false): Promise<Record<string, unknown> | null> {
    const ok = await this.ensureStarted();
    if (!ok || !this.proc) return null;
    return new Promise((resolve, reject) => {
      this.pendingQueue.push({
        resolve: (v) => resolve({ ...(v as Record<string, unknown>), worker_meta: this.meta }),
        reject,
      });
      this.proc!.stdin.write(JSON.stringify({ text, task, think }) + "\n");
    });
  }
}

const v2Bridge = new V2NeuralBridge();

app.get(["/", "/index.html"], (_req, res) => {
  res.setHeader("Content-Type", "text/html; charset=utf-8");
  res.sendFile(DASHBOARD_PATH);
});

app.get("/results.json", (_req, res) => {
  const payload = runtime.getEvaluationResults();
  res.json(payload);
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
    const body = req.body as { text?: unknown; task?: unknown; think?: unknown } | undefined;
    const text = typeof body?.text === "string" ? body.text : "";
    const task = typeof body?.task === "string" ? body.task : "recipient_extraction";
    const think = Boolean(body?.think);
    const neuralOut = text.trim() ? await v2Bridge.infer(text, task, think) : null;
    if (!neuralOut) {
      res.status(503).json({ error: "V2.0 pure-neural checkpoint or Python runtime not available" });
      return;
    }
    res.json({ source: "v2_pure_neural_live", ...neuralOut });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    res.status(500).json({ error: message });
  }
});

app.post("/api/v2/sandbox", async (req, res) => {
  try {
    const body = req.body as { text?: unknown; tier?: unknown } | undefined;
    const text = typeof body?.text === "string" ? body.text : "";
    const tier = body?.tier === "v2_base" ? "v2_base" : "v2_small";
    const analysis = analyzeSandboxInput(text, tier);
    const neuralLive = text.trim() ? await v2Bridge.infer(text, "recipient_extraction", false).catch(() => null) : null;
    const legacyReference = !neuralLive && text.trim() ? runtime.extractRecipient(text) : null;
    res.json({
      ...analysis,
      execution_mode: neuralLive ? "v2_pure_neural_live" : analysis.execution_mode,
      execution_notice: neuralLive
        ? `已连接本机 V2.0 纯神经检查点实时推理（零规则、零后处理，arch_hash=${String(neuralLive.arch_hash || "").slice(0, 12)}）。`
        : analysis.execution_notice,
      reference_preview: neuralLive
        ? {
            source: "v2_pure_neural_live",
            fields: neuralLive.fields,
            thinking_mode: neuralLive.thinking_mode || "fast_direct",
            think_trace: neuralLive.think_trace || "",
            confidence: neuralLive.confidence,
            json_valid: neuralLive.json_valid,
            notes: [
              `V2.0 纯神经端到端实时生成（置信度 ${neuralLive.confidence}，JSON 合法=${neuralLive.json_valid}，零规则清洗）。`,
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
});
