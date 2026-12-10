/**
 * BioChain-Net Visualization & Live Inference Server (Node.js / Express port of src/ui/server.py).
 * Listens on 0.0.0.0:3000 for AI Studio preview compatibility.
 */

import fs from "node:fs";
import path from "node:path";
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

app.post("/api/v2/sandbox", (req, res) => {
  try {
    const body = req.body as { text?: unknown; tier?: unknown } | undefined;
    const text = typeof body?.text === "string" ? body.text : "";
    const tier = body?.tier === "v2_base" ? "v2_base" : "v2_small";
    const analysis = analyzeSandboxInput(text, tier);
    const legacyReference = text.trim() ? runtime.extractRecipient(text) : null;
    res.json({
      ...analysis,
      reference_preview: analysis.matched_preset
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
