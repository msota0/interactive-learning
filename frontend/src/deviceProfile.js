// ════════════════════════════════════════════════════════════════════════════
// DEVICE PROFILE — a best-effort guess at what this browser/machine can handle,
// so the UI can steer weak devices away from the heavy model instead of letting
// the tab run out of memory. Never blocks anything; it only drives warnings and
// defaults.
//
// Signals (all optional; missing ones are treated as "unknown", not "weak"):
//   navigator.deviceMemory      Chromium only, rounded and capped at 8 (GB)
//   navigator.hardwareConcurrency  logical CPU cores
//   navigator.gpu               WebGPU API present (adapter may still be null)
//   navigator.connection.saveData  user asked to save data
//   crossOriginIsolated         multi-threaded WASM available (host headers)
// ════════════════════════════════════════════════════════════════════════════

import { usingServer } from "./llmClient";

function detect() {
  if (typeof navigator === "undefined") {
    return {
      mobile: false, memoryGB: null, cores: null, webgpu: false,
      isolated: false, saveData: false, lowEnd: false, reasons: [],
    };
  }
  const nav = navigator;
  const ua = nav.userAgent || "";
  const iPadOS = nav.platform === "MacIntel" && nav.maxTouchPoints > 1;
  const mobile =
    (nav.userAgentData && nav.userAgentData.mobile) ||
    /Android|iPhone|iPad|iPod|Mobile/i.test(ua) ||
    iPadOS;
  const memoryGB = typeof nav.deviceMemory === "number" ? nav.deviceMemory : null;
  const cores = nav.hardwareConcurrency || null;
  const webgpu = !!nav.gpu;
  const isolated = typeof self !== "undefined" && !!self.crossOriginIsolated;
  const saveData = !!(nav.connection && nav.connection.saveData);

  const reasons = [];
  if (mobile) reasons.push("phone or tablet");
  if (memoryGB != null && memoryGB <= 4) reasons.push(`~${memoryGB} GB RAM`);
  if (cores != null && cores <= 2) reasons.push(`${cores} CPU cores`);

  return {
    mobile, memoryGB, cores, webgpu, isolated, saveData,
    lowEnd: reasons.length > 0,
    reasons,
  };
}

export const device = detect();

// When the backend runs the models, this device's hardware doesn't matter.
// Only warn about weak hardware when inference is happening in the browser.
export function localCaution() {
  return device.lowEnd && !usingServer();
}

// Should this model get a "may be slow / may crash" warning on this device?
export function isRisky(model) {
  return !!(model && model.heavy && localCaution());
}

// One-line human summary of how models will run here.
export function describeDevice() {
  if (usingServer()) return "models run on the server, so any device works";
  const engine = device.webgpu
    ? "GPU acceleration (WebGPU) available"
    : "no WebGPU, models run on the CPU";
  const threads = device.isolated
    ? "multi-threaded"
    : "single-threaded (page is not cross-origin isolated, so it's slower)";
  return `${engine} · CPU path ${threads}`;
}
