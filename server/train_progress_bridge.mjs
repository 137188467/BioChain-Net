/**
 * Tail a running train_sft log and bridge its stdout progress into the JSON files
 * the dashboard polls (/api/training_progress -> data/training_progress.json,
 * /api/last_training -> data/last_training.json). Read-only on the log; never
 * touches the training process. Self-exits when the checkpoint-saved line appears.
 *
 * Usage: node server/train_progress_bridge.mjs <log> <epochs> <samples> <tier> <batch>
 */
import fs from "node:fs";

const LOG = process.argv[2] || "data/retrain_sft_base.log";
const EPOCHS = Number(process.argv[3] || 4);
const SAMPLES = Number(process.argv[4] || 24462);
const TIER = process.argv[5] || "v2_base";
const BATCH = Number(process.argv[6] || 16);
const PROGRESS = "data/training_progress.json";
const LAST = "data/last_training.json";
const EST_TOTAL = Math.ceil(SAMPLES / BATCH) * EPOCHS;

let offset = 0;
let buf = "";
let last = null;
let valLoss = null;
const history = [];
const valHistory = [];
let firstWall = null;
let prevWall = null;
let prevStep = 0;
let rate = 0;
let done = false;

function atomicWrite(p, obj) {
  const tmp = `${p}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(obj));
  fs.renameSync(tmp, p);
}

function publishRunning() {
  const now = Date.now();
  const step = last?.step ?? 0;
  const total = last?.total_steps ?? EST_TOTAL;
  const remaining = Math.max(0, total - step);
  atomicWrite(PROGRESS, {
    running: true,
    phase: last ? "training" : "starting",
    stage: "M3_sft",
    tier: TIER,
    epoch: last?.epoch ?? 0,
    epochs: EPOCHS,
    step,
    total_steps: total,
    pct: total ? step / total : 0,
    loss: last?.loss ?? null,
    lr: last?.lr ?? null,
    vram_mb: last?.vram_mb ?? null,
    samples: SAMPLES,
    val_loss: valLoss,
    steps_per_sec: rate ? Number(rate.toFixed(2)) : null,
    eta_sec: rate > 0 ? Math.round(remaining / rate) : null,
    elapsed_ms: firstWall ? now - firstWall : 0,
    loss_history: history,
    val_history: valHistory,
    updated_at: now / 1000,
  });
}

function finish(ckpt, archHash, elapsedSec) {
  done = true;
  const now = Date.now();
  const total = last?.total_steps ?? EST_TOTAL;
  atomicWrite(PROGRESS, {
    running: false,
    phase: "done",
    stage: "M3_sft",
    tier: TIER,
    epoch: EPOCHS,
    epochs: EPOCHS,
    step: total,
    total_steps: total,
    pct: 1,
    loss: last?.loss ?? null,
    lr: last?.lr ?? null,
    vram_mb: last?.vram_mb ?? null,
    samples: SAMPLES,
    val_loss: valLoss,
    steps_per_sec: rate ? Number(rate.toFixed(2)) : null,
    eta_sec: 0,
    elapsed_ms: Math.round(elapsedSec * 1000),
    checkpoint: ckpt,
    arch_hash: archHash,
    loss_history: history,
    val_history: valHistory,
    updated_at: now / 1000,
  });
  atomicWrite(LAST, {
    tier: TIER,
    samples_processed: SAMPLES,
    epochs: EPOCHS,
    train_steps: total,
    loss_final: last?.loss ?? null,
    val_loss_final: valLoss,
    vram_mb_peak: last?.vram_mb ?? null,
    elapsed_ms: Math.round(elapsedSec * 1000),
    ms_per_step: total ? Number(((elapsedSec * 1000) / total).toFixed(3)) : null,
    checkpoint: ckpt,
    arch_hash: archHash,
    updated_at: now / 1000,
  });
  console.log(`[bridge] done -> ${ckpt} arch=${archHash} elapsed=${elapsedSec}s`);
}

function parseLine(raw) {
  const line = raw.trim();
  if (!line) return;
  const m = line.match(/Saved verified M3 SFT checkpoint to (\S+) \(arch_hash=([0-9a-f]+), elapsed=([\d.]+)s\)/);
  if (m) {
    finish(m[1], m[2], Number(m[3]));
    return;
  }
  const m2 = line.match(/Saved verified M2 pretrain checkpoint to (\S+) \(arch_hash=([0-9a-f]+), val_bpb=[\d.]+ -> ([\d.]+)\)/);
  if (m2) {
    valLoss = Number(m2[3]);
    const elapsedSec = firstWall ? (Date.now() - firstWall) / 1000 : 0;
    finish(m2[1], m2[2], elapsedSec);
    return;
  }
  if (!line.startsWith("{")) return;
  let obj;
  try {
    obj = JSON.parse(line);
  } catch {
    return;
  }
  if (obj.stage === "M3_sft" || obj.stage === "M2_pretrain") {
    const now = Date.now();
    if (firstWall == null) {
      firstWall = now;
      prevWall = now;
      prevStep = obj.step;
    } else {
      const dt = (now - prevWall) / 1000;
      const ds = obj.step - prevStep;
      if (dt > 0.2 && ds > 0) rate = ds / dt;
      prevWall = now;
      prevStep = obj.step;
    }
    last = obj;
    if (!history.length || obj.step > history[history.length - 1].step) {
      history.push({ step: obj.step, loss: obj.loss, epoch: obj.epoch });
    }
    publishRunning();
  } else if (obj.stage === "M3_sft_val") {
    valLoss = obj.val_loss;
    valHistory.push({ step: last?.step ?? 0, epoch: obj.epoch, val_loss: obj.val_loss });
    publishRunning();
  }
}

function tick() {
  let st;
  try {
    st = fs.statSync(LOG);
  } catch {
    return;
  }
  if (st.size < offset) {
    offset = 0;
    buf = "";
  }
  if (st.size > offset) {
    const len = st.size - offset;
    const chunk = Buffer.alloc(len);
    const fd = fs.openSync(LOG, "r");
    fs.readSync(fd, chunk, 0, len, offset);
    fs.closeSync(fd);
    offset = st.size;
    buf += chunk.toString("utf8").replace(/\0/g, "").replace(/\uFEFF/g, "");
    let idx;
    while ((idx = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, idx);
      buf = buf.slice(idx + 1);
      parseLine(line);
    }
  }
}

publishRunning();
tick();
console.log(`[bridge] tailing ${LOG} -> ${PROGRESS} (epochs=${EPOCHS}, samples=${SAMPLES}, tier=${TIER})`);
const timer = setInterval(() => {
  tick();
  if (done) {
    clearInterval(timer);
    process.exit(0);
  }
}, 1000);