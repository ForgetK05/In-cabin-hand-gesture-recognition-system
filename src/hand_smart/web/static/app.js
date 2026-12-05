let latestState = null;
let selectedUploadFile = null;
let rulesDirty = false;
let ws = null;

// --- Tab navigation ---
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

async function apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `HTTP ${resp.status}`);
  }
  return data;
}

// --- WebSocket real-time state ---
function connectWs() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/state`);
  const wsPill = document.getElementById("pill-ws");

  ws.onopen = () => {
    wsPill.textContent = "Đã kết nối";
    wsPill.className = "pill pill-ok";
  };
  ws.onmessage = (ev) => {
    const state = JSON.parse(ev.data);
    renderState(state);
  };
  ws.onclose = () => {
    wsPill.textContent = "Mất kết nối — thử lại...";
    wsPill.className = "pill pill-warn";
    setTimeout(connectWs, 1500);
  };
}

function renderState(s) {
  latestState = s;

  // Topbar pills
  document.getElementById("pill-pipeline").textContent =
    `Pipeline: ${s.vision.active_pipeline === "detect" ? "YOLO Detect" : "Pose + MLP"}`;
  document.getElementById("pill-fps").textContent = `FPS: ${s.fps}`;
  const lockPill = document.getElementById("pill-lock");
  lockPill.classList.toggle("hidden", !s.rules.gesture_locked);
  lockPill.className = s.rules.gesture_locked ? "pill pill-danger" : "pill hidden";

  // Camera info
  const cam = s.camera;
  document.getElementById("cam-label").textContent =
    `${cam.name || cam.camera_id} (${cam.room})${cam.is_fallback_mock ? " • Demo Mock" : ""}`;
  document.getElementById("btn-cam-pause").textContent = s.camera_paused ? "Tiếp tục Camera" : "Tạm dừng";
  document.getElementById("btn-mirror").textContent = `Lật gương: ${s.vision.mirror ? "BẬT" : "TẮT"}`;
  document.getElementById("btn-overlay").textContent = `Khung/Khớp: ${s.vision.draw_overlay ? "BẬT" : "TẮT"}`;

  // Gesture HUD
  const g = s.gesture;
  document.getElementById("hud-gesture").textContent = g.name || "Chưa phát hiện bàn tay";
  document.getElementById("hud-conf").textContent = g.name ? `(${Math.round(g.confidence * 100)}%)` : "";
  document.getElementById("hud-candidate").textContent = g.candidate_action;
  document.getElementById("hud-progress-bar").style.width = `${Math.round(g.hold_progress * 100)}%`;

  const sys = s.devices.system;
  document.getElementById("hud-banner").textContent = s.vision.error
    ? `Cảnh báo AI: ${s.vision.error}`
    : sys.status_message;
  document.getElementById("hud-slot").textContent = s.rules.selected_slot
    ? `Đang chọn Slot ${s.rules.selected_slot}`
    : "";

  const confirmBox = document.getElementById("confirm-banner");
  if (s.rules.pending_confirmation) {
    confirmBox.classList.remove("hidden");
    document.getElementById("confirm-text").textContent =
      `Chờ xác nhận: ${s.rules.pending_confirmation} (giơ OK hoặc bấm nút)`;
  } else {
    confirmBox.classList.add("hidden");
  }

  // Devices
  const ac = s.devices.ac;
  const acBadge = document.getElementById("ac-badge");
  acBadge.textContent = ac.on ? "BẬT" : "TẮT";
  acBadge.className = `state-badge ${ac.on ? "on" : "off"}`;
  document.getElementById("ac-temp").textContent = ac.temp;

  const light = s.devices.light;
  const lightBadge = document.getElementById("light-badge");
  lightBadge.textContent = light.on ? "BẬT" : "TẮT";
  lightBadge.className = `state-badge ${light.on ? "on" : "off"}`;
  document.getElementById("light-bright").textContent = light.brightness;
  document.getElementById("light-bar").style.width = `${light.on ? light.brightness : 0}%`;

  const call = s.devices.call;
  const callBadge = document.getElementById("call-badge");
  const callLabels = {
    IDLE: ["KHÔNG CÓ", "off"],
    INCOMING: ["ĐANG GỌI ĐẾN!", "ringing"],
    IN_CALL: ["ĐANG NGHE", "on"],
    ENDED: ["ĐÃ KẾT THÚC", "off"],
  };
  const [cTxt, cCls] = callLabels[call.state] || [call.state, "off"];
  callBadge.textContent = cTxt;
  callBadge.className = `state-badge ${cCls}`;
  document.getElementById("call-ctx-label").textContent =
    `Ngữ cảnh gọi: ${call.strict_context ? "BẬT (Chỉ khi có gọi)" : "TẮT (Test tự do)"}`;

  const media = s.devices.media;
  const mediaBadge = document.getElementById("media-badge");
  mediaBadge.textContent = media.playing ? "ĐANG PHÁT" : "TẠM DỪNG";
  mediaBadge.className = `state-badge ${media.playing ? "on" : "off"}`;
  document.getElementById("media-vol").textContent = media.volume;

  // Render models, cameras, adapters, logs
  renderModels(s);
  renderCamerasAndAdapters(s);
  if (!rulesDirty) {
    renderRulesTable(s);
  }
  renderEvents(s.events);
}

function renderModels(s) {
  document.getElementById("btn-rollback-model").disabled = !s.has_rollback;
  const tbody = document.getElementById("models-tbody");
  tbody.innerHTML = "";
  for (const m of s.models) {
    const tr = document.createElement("tr");
    const metricEntries = Object.entries(m.train_metrics || {})
      .slice(0, 3)
      .map(([k, v]) => `${k.replace("metrics/", "")}: ${v}`)
      .join("<br/>");
    const warns = [...(m.warnings || [])];
    if (m.missing_gestures && m.missing_gestures.length > 0) {
      warns.push(`Thiếu cử chỉ trong luật: ${m.missing_gestures.slice(0, 5).join(", ")}`);
    }
    const warnHtml = warns.length
      ? warns.map((w) => `<span class="warn-tag">${w}</span>`).join("<br/>")
      : `<span class="ok-tag">Sẵn sàng</span>`;

    const canActivate = ["gesture_detector", "hand_pose", "custom_mlp"].includes(m.role);
    tr.innerHTML = `
      <td><strong>${m.model_id}</strong><br/><span class="muted">${m.source_filename}</span></td>
      <td>${m.role}</td>
      <td>${m.num_classes}</td>
      <td>${metricEntries || "--"}</td>
      <td>${warnHtml}</td>
      <td>${m.is_active ? '<span class="ok-tag">ĐANG DÙNG</span>' : '<span class="muted">Chờ</span>'}</td>
      <td>
        <div class="btn-group">
          ${canActivate && !m.is_active ? `<button class="btn btn-sm btn-primary" onclick="activateModel('${m.model_id}', '${m.role}')">Kích hoạt</button>` : ""}
          ${!m.is_active ? `<button class="btn btn-sm btn-danger" onclick="deleteModel('${m.model_id}')">Xóa</button>` : ""}
        </div>
      </td>
    `;
    tbody.appendChild(tr);
  }
}

function renderCamerasAndAdapters(s) {
  const camContainer = document.getElementById("cameras-list");
  camContainer.innerHTML = "";
  for (const c of s.cameras) {
    const div = document.createElement("div");
    div.className = "item-row";
    div.innerHTML = `
      <div>
        <strong>${c.name}</strong> <span class="muted">(${c.source_type} • ${c.room})</span>
        <div class="muted">${c.source}</div>
      </div>
      <div class="btn-group">
        ${c.is_active ? '<span class="ok-tag">Đang chạy</span>' : `<button class="btn btn-sm btn-primary" onclick="selectCamera('${c.camera_id}')">Chọn</button>`}
        ${!c.is_active ? `<button class="btn btn-sm btn-danger" onclick="removeCamera('${c.camera_id}')">Xóa</button>` : ""}
      </div>
    `;
    camContainer.appendChild(div);
  }

  const adContainer = document.getElementById("adapters-list");
  adContainer.innerHTML = "";
  for (const a of s.adapters) {
    const div = document.createElement("div");
    div.className = "item-row";
    div.innerHTML = `
      <div><strong>${a.name}</strong></div>
      <div>${a.enabled ? '<span class="ok-tag">ĐANG BẬT</span>' : '<span class="muted">Đã tắt (cấu hình trong YAML)</span>'}</div>
    `;
    adContainer.appendChild(div);
  }
}

function renderRulesTable(s) {
  document.getElementById("rules-pipeline-name").textContent = s.vision.active_pipeline;
  const tbody = document.getElementById("rules-tbody");
  tbody.innerHTML = "";

  const gestures = s.vision.supported_gestures || [];
  const catalog = s.rules.action_catalog || [];
  for (const [gName, actCode] of Object.entries(s.rules.active_mappings || {})) {
    appendRuleRow(tbody, gestures, catalog, gName, actCode);
  }
}

function appendRuleRow(tbody, gestures, catalog, selectedGesture, selectedAction) {
  const tr = document.createElement("tr");
  const gOptions = [...new Set([...gestures, selectedGesture].filter(Boolean))]
    .map((g) => `<option value="${g}" ${g === selectedGesture ? "selected" : ""}>${g}</option>`)
    .join("");
  const aOptions = catalog
    .map((a) => `<option value="${a.code}" ${a.code === selectedAction ? "selected" : ""}>${a.device}: ${a.label} (${a.code})</option>`)
    .join("");

  tr.innerHTML = `
    <td><select class="rule-gesture">${gOptions}</select></td>
    <td><select class="rule-action">${aOptions}</select></td>
    <td><button class="btn btn-sm btn-danger" onclick="this.closest('tr').remove(); rulesDirty = true;">Xóa</button></td>
  `;
  tr.querySelectorAll("select").forEach((sel) => sel.addEventListener("change", () => { rulesDirty = true; }));
  tbody.appendChild(tr);
}

function renderEvents(events) {
  const tbody = document.getElementById("events-tbody");
  tbody.innerHTML = "";
  for (const ev of events || []) {
    const adText = (ev.adapters || []).map((a) => `${a.adapter}: ${a.ok ? "OK" : a.message}`).join(", ") || "--";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${ev.time_str}</td>
      <td>${ev.source}</td>
      <td><code>${ev.gesture || "-"}</code></td>
      <td><code>${ev.action}</code></td>
      <td>${ev.device}</td>
      <td>${ev.message}</td>
      <td>${adText}</td>
    `;
    tbody.appendChild(tr);
  }
}

// --- Actions ---
async function sendManualAction(action) {
  const s = await apiJson("/api/devices/action", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action }),
  });
  renderState(s);
}

async function triggerIncomingCall() {
  renderState(await apiJson("/api/devices/call/incoming", { method: "POST" }));
}

async function toggleCallContext() {
  renderState(await apiJson("/api/devices/call/context", { method: "POST" }));
}

async function resetAllDevices() {
  renderState(await apiJson("/api/devices/reset", { method: "POST" }));
}

async function activateModel(modelId, role) {
  const payload =
    role === "gesture_detector"
      ? { pipeline: "detect", detector_id: modelId }
      : role === "hand_pose"
      ? { pipeline: "pose_mlp", pose_id: modelId }
      : { pipeline: "pose_mlp", mlp_id: modelId };
  try {
    renderState(
      await apiJson("/api/models/activate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
    );
  } catch (e) {
    alert(e.message);
  }
}

async function deleteModel(modelId) {
  if (!confirm(`Xóa model '${modelId}'?`)) return;
  try {
    renderState(await apiJson(`/api/models/${modelId}`, { method: "DELETE" }));
  } catch (e) {
    alert(e.message);
  }
}

async function selectCamera(cameraId) {
  renderState(await apiJson(`/api/cameras/${cameraId}/select`, { method: "POST" }));
}

async function removeCamera(cameraId) {
  renderState(await apiJson(`/api/cameras/${cameraId}`, { method: "DELETE" }));
}

// --- UI Event listeners ---
document.getElementById("btn-cam-pause").addEventListener("click", async () => {
  renderState(await apiJson("/api/camera/toggle", { method: "POST" }));
});
document.getElementById("btn-mirror").addEventListener("click", async () => {
  if (!latestState) return;
  renderState(await apiJson("/api/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ vision: { mirror: !latestState.vision.mirror } }),
  }));
});
document.getElementById("btn-overlay").addEventListener("click", async () => {
  if (!latestState) return;
  renderState(await apiJson("/api/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ vision: { draw_overlay: !latestState.vision.draw_overlay } }),
  }));
});
document.getElementById("btn-snapshot").addEventListener("click", async () => {
  const res = await apiJson("/api/camera/snapshot", { method: "POST" });
  alert(res.saved_path ? `Đã lưu ảnh tại: ${res.saved_path}` : "Chưa có khung hình để lưu.");
});

// Model upload / drag & drop
const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("model-file-input");
fileInput.addEventListener("change", () => {
  selectedUploadFile = fileInput.files[0] || null;
  document.getElementById("selected-file-name").textContent = selectedUploadFile ? selectedUploadFile.name : "Chưa chọn file";
});
dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("dragover"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (e.dataTransfer.files.length) {
    selectedUploadFile = e.dataTransfer.files[0];
    document.getElementById("selected-file-name").textContent = selectedUploadFile.name;
  }
});

document.getElementById("btn-upload-model").addEventListener("click", async () => {
  if (!selectedUploadFile) return alert("Hãy chọn file .pt hoặc .zip trước.");
  const statusEl = document.getElementById("upload-status");
  statusEl.textContent = "Đang nhập và kiểm tra model trên GPU/CPU...";
  const fd = new FormData();
  fd.append("file", selectedUploadFile);
  fd.append("custom_name", document.getElementById("model-custom-name").value);
  fd.append("activate", document.getElementById("model-activate-after").checked ? "true" : "false");
  try {
    const res = await apiJson("/api/models/import", { method: "POST", body: fd });
    statusEl.textContent = `Thành công: ${res.manifest.model_id} (${res.manifest.role}, ${res.manifest.num_classes} lớp)`;
    renderState(res.state);
  } catch (e) {
    statusEl.textContent = `Lỗi: ${e.message}`;
  }
});

document.getElementById("btn-scan-inbox").addEventListener("click", async () => {
  const res = await apiJson("/api/models/scan", { method: "POST" });
  document.getElementById("upload-status").textContent = `Đã quét inbox: nhập ${res.imported.length} model.`;
  renderState(res.state);
});

document.getElementById("btn-rollback-model").addEventListener("click", async () => {
  try {
    renderState(await apiJson("/api/models/rollback", { method: "POST" }));
  } catch (e) {
    alert(e.message);
  }
});

document.getElementById("btn-apply-pipeline").addEventListener("click", async () => {
  const pipeline = document.getElementById("cfg-pipeline").value;
  const conf = parseFloat(document.getElementById("cfg-conf").value);
  const hold = parseFloat(document.getElementById("cfg-hold").value);
  try {
    await apiJson("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ vision: { conf }, control: { hold_duration: hold } }),
    });
    renderState(await apiJson("/api/models/activate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pipeline }),
    }));
  } catch (e) {
    alert(e.message);
  }
});

document.getElementById("btn-add-camera").addEventListener("click", async () => {
  const payload = {
    camera_id: document.getElementById("cam-id").value.trim(),
    name: document.getElementById("cam-name").value.trim(),
    room: document.getElementById("cam-room").value.trim() || "living_room",
    source_type: document.getElementById("cam-type").value,
    source: document.getElementById("cam-source").value.trim(),
  };
  if (!payload.camera_id || !payload.name || !payload.source) {
    return alert("Vui lòng điền đủ ID, Tên và Nguồn camera.");
  }
  try {
    renderState(await apiJson("/api/cameras", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }));
  } catch (e) {
    alert(e.message);
  }
});

document.getElementById("btn-add-rule").addEventListener("click", () => {
  if (!latestState) return;
  rulesDirty = true;
  const tbody = document.getElementById("rules-tbody");
  const gestures = latestState.vision.supported_gestures || [];
  const catalog = latestState.rules.action_catalog || [];
  appendRuleRow(tbody, gestures, catalog, gestures[0] || "", catalog[0]?.code || "AC_ON");
});

document.getElementById("btn-save-rules").addEventListener("click", async () => {
  if (!latestState) return;
  const mappings = {};
  document.querySelectorAll("#rules-tbody tr").forEach((tr) => {
    const g = tr.querySelector(".rule-gesture").value;
    const a = tr.querySelector(".rule-action").value;
    if (g && a) mappings[g] = a;
  });
  const s = await apiJson("/api/rules/mappings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pipeline: latestState.vision.active_pipeline, mappings }),
  });
  rulesDirty = false;
  renderState(s);
});

document.getElementById("btn-preset-incabin").addEventListener("click", async () => {
  try {
    const s = await apiJson("/api/rules/preset/incabin_13", { method: "POST" });
    rulesDirty = false;
    renderState(s);
  } catch (e) {
    alert(e.message);
  }
});

document.getElementById("btn-reset-rules").addEventListener("click", async () => {
  const s = await apiJson("/api/rules/reset", { method: "POST" });
  rulesDirty = false;
  renderState(s);
});

// Initial load
apiJson("/api/state").then((s) => {
  document.getElementById("cfg-pipeline").value = s.vision.active_pipeline;
  document.getElementById("cfg-conf").value = s.vision.conf;
  document.getElementById("cfg-hold").value = s.control.hold_duration;
  renderState(s);
});
connectWs();
