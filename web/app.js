/* Meme Booth — Direction B (Indie Zine / Instant Photo Booth) Multi-Pack Controller */
(() => {
  let packs = [];
  let activePackId = "classic";
  let activePackMeta = null;
  let catalog = [];
  let catalogById = {};
  let currentFilter = "all";
  let lastShownMemeId = null;
  let lastManualMemeId = null;
  let lastTrainedSig = "";
  let lastCamRes = "";
  let lastState = null;
  let calibDismissed = false;
  let packSyncInFlight = false;
  let toastTimer = null;

  const PRESET_LABELS = {
    "640x360": "640×360 (360p)",
    "640x480": "640×480 (480p)",
    "960x540": "960×540 (540p)",
    "1280x720": "1280×720 (HD)",
    "1920x1080": "1920×1080 (Full HD)",
  };

  const CATEGORY_SHORT_LABELS = {
    "Biểu Cảm Mặt": "Biểu cảm mặt",
    "Cử Chỉ 1 Tay": "1 tay",
    "1 Tay + Mặt": "Tay + mặt",
    "2 Tay": "2 tay",
    "Vật Thể (YOLO)": "Ly & ĐT",
  };

  const stage = document.getElementById("spatialStage");
  const camCard = document.getElementById("camCard");
  const brandName = document.getElementById("brandName");
  const packSelect = document.getElementById("packSelect");
  const liveLed = document.getElementById("liveLed");
  const vfTallyTag = document.getElementById("vfTallyTag");
  const camResLabel = document.getElementById("camResLabel");
  const memeCard = document.getElementById("memeCard");
  const memeImg = document.getElementById("memeImg");
  const memeIdle = document.getElementById("memeIdle");
  const memeTitle = document.getElementById("memeTitle");
  const memeCategory = document.getElementById("memeCategory");
  const memePoseDesc = document.getElementById("memePoseDesc");
  const memeSourceBadge = document.getElementById("memeSourceBadge");
  const memeConfTag = document.getElementById("memeConfTag");
  const btnExitPreview = document.getElementById("btnExitPreview");
  const btnTopExitPreview = document.getElementById("btnTopExitPreview");

  const camControl = document.getElementById("camControl");
  const btnCamSource = document.getElementById("btnCamSource");
  const camSourceLabel = document.getElementById("camSourceLabel");
  const camPopover = document.getElementById("camPopover");
  const btnRefreshCams = document.getElementById("btnRefreshCams");
  const localCamList = document.getElementById("localCamList");
  const phoneQrBox = document.getElementById("phoneQrBox");
  const phoneConnBadge = document.getElementById("phoneConnBadge");
  const phoneUrlText = document.getElementById("phoneUrlText");
  const btnUsePhoneWeb = document.getElementById("btnUsePhoneWeb");
  const btnStopPhoneSrv = document.getElementById("btnStopPhoneSrv");
  const camUrlInput = document.getElementById("camUrlInput");
  const btnConnectUrl = document.getElementById("btnConnectUrl");
  const usbStatusChips = document.getElementById("usbStatusChips");
  const usbInstallMsg = document.getElementById("usbInstallMsg");
  const usbHints = document.getElementById("usbHints");
  const usbFacingSel = document.getElementById("usbFacingSel");
  const btnInstallAndroidUsb = document.getElementById("btnInstallAndroidUsb");
  const btnStartAndroidUsb = document.getElementById("btnStartAndroidUsb");
  const btnStopAndroidUsb = document.getElementById("btnStopAndroidUsb");

  const resControl = document.getElementById("resControl");
  const resSelect = document.getElementById("resSelect");
  const resPopover = document.getElementById("resPopover");
  const resWidthInput = document.getElementById("resWidthInput");
  const resHeightInput = document.getElementById("resHeightInput");
  const btnApplyCustomRes = document.getElementById("btnApplyCustomRes");
  const btnCloseCustomRes = document.getElementById("btnCloseCustomRes");

  const fpsPill = document.getElementById("fpsPill");
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
  const holdFill = document.getElementById("holdFill");

  const debugChips = document.getElementById("debugChips");
  const dbgHands = document.getElementById("dbgHands");
  const dbgGesture = document.getElementById("dbgGesture");
  const dbgEmotion = document.getElementById("dbgEmotion");
  const dbgAU = document.getElementById("dbgAU");
  const dbgCup = document.getElementById("dbgCup");
  const dbgRaw = document.getElementById("dbgRaw");

  const calibPrompt = document.getElementById("calibPrompt");
  const btnCalibPromptNow = document.getElementById("btnCalibPromptNow");
  const btnCalibPromptLater = document.getElementById("btnCalibPromptLater");

  const jobOverlay = document.getElementById("jobOverlay");
  const jobBadge = document.getElementById("jobBadge");
  const jobTitle = document.getElementById("jobTitle");
  const jobSub = document.getElementById("jobSub");
  const jobFill = document.getElementById("jobFill");

  const btnFaceExpr = document.getElementById("btnFaceExpr");
  const btnDebug = document.getElementById("btnDebug");
  const btnCalib = document.getElementById("btnCalib");
  const btnSnap = document.getElementById("btnSnap");
  const indexSection = document.getElementById("indexSection");
  const indexTitle = document.getElementById("indexTitle");
  const filterChips = document.getElementById("filterChips");
  const memeGrid = document.getElementById("memeGrid");
  const toastEl = document.getElementById("toast");

  function showToast(msg) {
    if (!msg) return;
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 3000);
  }

  async function sendControl(key, value) {
    try {
      const res = await fetch("/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key, value }),
      });
      const data = await res.json();
      if (data.toast) showToast(data.toast);
      return data;
    } catch (_) {
      showToast("Không gửi được lệnh tới server cục bộ");
    }
  }

  // ==================== First-Run Calibration Prompt ====================
  function syncCalibrationPrompt(state) {
    if (!state || typeof state.calibrated !== "boolean") return;
    const isCalibrated = state.calibrated;
    btnCalib.classList.toggle("zine-btn-lemon", !isCalibrated);
    if (calibPrompt) {
      const shouldShow = !isCalibrated && !state.job && !calibDismissed;
      calibPrompt.classList.toggle("hidden", !shouldShow);
    }
  }

  if (btnCalibPromptNow) {
    btnCalibPromptNow.addEventListener("click", () => sendControl("calibrate", "1"));
  }
  if (btnCalibPromptLater) {
    btnCalibPromptLater.addEventListener("click", () => {
      calibDismissed = true;
      if (calibPrompt) calibPrompt.classList.add("hidden");
    });
  }

  // ==================== Multi-Pack Switcher & Dynamic Filter Tabs ====================
  function renderPackSelect() {
    if (!packSelect || !packs.length) return;
    packSelect.innerHTML = "";
    packs.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.short_name || p.name;
      packSelect.appendChild(opt);
    });
    packSelect.value = activePackId;
  }

  function rebuildFilterTabs() {
    if (!filterChips) return;
    currentFilter = "all";
    filterChips.innerHTML = "";

    const primaryCats = ["Biểu Cảm Mặt", "Cử Chỉ 1 Tay", "1 Tay + Mặt", "2 Tay"];
    const presentCats = [];
    catalog.forEach((m) => {
      if (m.category && !presentCats.includes(m.category)) presentCats.push(m.category);
    });

    const tabs = [{ key: "all", label: `Tất cả (${catalog.length})` }];
    primaryCats.forEach((cat) => {
      if (presentCats.includes(cat)) {
        tabs.push({ key: cat, label: CATEGORY_SHORT_LABELS[cat] || cat });
      }
    });

    const extraCats = presentCats.filter((c) => !primaryCats.includes(c));
    if (extraCats.length === 1) {
      const cat = extraCats[0];
      tabs.push({ key: cat, label: CATEGORY_SHORT_LABELS[cat] || cat });
    } else if (extraCats.length > 1) {
      tabs.push({ key: "other", label: "Toàn thân & ly" });
    }
    tabs.push({ key: "trained", label: "Đã dạy" });

    tabs.forEach((t) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "filter-tab" + (t.key === "all" ? " active" : "");
      btn.dataset.filter = t.key;
      btn.textContent = t.label;
      btn.addEventListener("click", () => {
        currentFilter = t.key;
        filterChips.querySelectorAll(".filter-tab").forEach((b) => b.classList.toggle("active", b === btn));
        renderGrid(window.__lastTrainedCounts || {}, lastShownMemeId);
      });
      filterChips.appendChild(btn);
    });
  }

  function applyPackData(packId, newCatalog, packMeta) {
    activePackId = packId || "classic";
    activePackMeta = packMeta || packs.find((p) => p.id === activePackId) || activePackMeta;
    catalog = Array.isArray(newCatalog) ? newCatalog : [];
    catalogById = Object.fromEntries(catalog.map((m) => [m.id, m]));
    lastShownMemeId = null;
    lastManualMemeId = null;
    lastTrainedSig = "";

    if (packSelect && packSelect.value !== activePackId) {
      packSelect.value = activePackId;
    }
    if (brandName && activePackMeta && activePackMeta.brand_name) {
      brandName.textContent = activePackMeta.brand_name;
    }
    if (indexTitle) {
      const heading = activePackMeta
        ? `Danh mục ${activePackMeta.name}`
        : `Danh mục ${catalog.length} tư thế & biểu cảm`;
      indexTitle.textContent = heading;
      if (indexSection) indexSection.setAttribute("aria-label", heading);
    }
    rebuildFilterTabs();
    renderGrid(window.__lastTrainedCounts || {}, null);
  }

  async function syncPackFromServer(packId) {
    if (packSyncInFlight) return;
    packSyncInFlight = true;
    try {
      const r = await fetch(`/api/catalog?pack=${encodeURIComponent(packId)}`);
      if (r.ok) {
        const newCat = await r.json();
        const meta = packs.find((p) => p.id === packId) || null;
        applyPackData(packId, newCat, meta);
        if (lastState) updateShowcase(lastState);
      }
    } catch (_) {
    } finally {
      packSyncInFlight = false;
    }
  }

  if (packSelect) {
    packSelect.addEventListener("change", async () => {
      const targetPack = packSelect.value;
      const resp = await sendControl("pack", targetPack);
      if (resp && resp.pack_id && Array.isArray(resp.catalog)) {
        applyPackData(resp.pack_id, resp.catalog, resp.pack || null);
        if (lastState) {
          updateShowcase({
            ...lastState,
            pack_id: resp.pack_id,
            pack_name: resp.pack ? resp.pack.name : lastState.pack_name,
            brand_name: resp.pack ? resp.pack.brand_name : lastState.brand_name,
            uses_phone: resp.pack ? resp.pack.uses_phone : lastState.uses_phone,
            idle: resp.pack ? resp.pack.idle : null,
            calibrated: typeof resp.calibrated === "boolean" ? resp.calibrated : lastState.calibrated,
            active_meme_id: null,
            manual_meme_id: null,
          });
        }
      } else {
        await syncPackFromServer(targetPack);
      }
    });
  }

  // ==================== Camera Source Picker (Local + Mode A URL + Mode B Phone QR + Mode C Android USB) ====================
  let camPollTimer = null;

  function renderCamerasInfo(info) {
    if (!info) return;
    if (info.active_label) {
      camSourceLabel.textContent = info.active_label;
    }

    const locals = info.local || [];
    localCamList.innerHTML = "";
    if (!locals.length) {
      localCamList.innerHTML = `<div class="res-pop-hint">Không tìm thấy camera cục bộ.</div>`;
    } else {
      locals.forEach((c) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cam-item" + (info.active_source === c.id ? " active" : "");
        const tag = c.virtual ? `${c.path} · Ảo` : c.path;
        btn.innerHTML = `<span>${c.name}</span><span class="cam-item-sub">${tag}</span>`;
        btn.addEventListener("click", async () => {
          const resp = await sendControl("camera_source", c.id);
          if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
          closeCamPopover();
        });
        localCamList.appendChild(btn);
      });
    }

    const ph = info.phone || {};
    if (ph.running && ph.qr_svg) {
      phoneQrBox.innerHTML = ph.qr_svg;
      phoneUrlText.textContent = ph.url || "—";
    } else if (!ph.running) {
      phoneQrBox.textContent = "Chưa bật cổng ĐT";
      phoneUrlText.textContent = "Bấm tab này hoặc nút bên dưới để bật HTTPS /phone";
    }
    phoneConnBadge.classList.toggle("connected", Boolean(ph.connected));
    phoneConnBadge.textContent = ph.connected ? `Đã kết nối · ${ph.phone_fps || 0} fps` : (ph.running ? "Chờ quét QR..." : "Chưa bật");

    if (info.last_url && !camUrlInput.value) {
      camUrlInput.value = info.last_url;
    }

    const usb = info.android_usb || {};
    const distro = usb.distro || {};
    const distroLabel = distro.name ? `${distro.name}${distro.pkg_manager ? " · " + distro.pkg_manager : ""}` : "Linux";
    usbStatusChips.innerHTML = "";
    const chipItems = [
      [distroLabel, Boolean(usb.supported_os)],
      ["adb", Boolean(usb.has_adb)],
      ["scrcpy", Boolean(usb.has_scrcpy)],
      ["v4l2loopback", Boolean(usb.sinks && usb.sinks.length)],
      [`USB (${(usb.adb_devices || []).length})`, Boolean(usb.adb_devices && usb.adb_devices.length)],
    ];
    chipItems.forEach(([lbl, ok]) => {
      const sp = document.createElement("span");
      sp.className = "usb-chip" + (ok ? " ok" : "");
      sp.textContent = `${lbl}: ${ok ? "OK" : "Thiếu"}`;
      usbStatusChips.appendChild(sp);
    });

    if (usbInstallMsg) {
      const stName = usb.install_state || "idle";
      const msgTxt = usb.install_message || "";
      if (stName !== "idle" && msgTxt) {
        usbInstallMsg.textContent = msgTxt;
        usbInstallMsg.classList.remove("hidden", "is-done", "is-error");
        if (stName === "done") usbInstallMsg.classList.add("is-done");
        else if (stName === "error") usbInstallMsg.classList.add("is-error");
      } else {
        usbInstallMsg.classList.add("hidden");
      }
    }

    usbHints.innerHTML = "";
    (usb.hints || []).forEach((h) => {
      const div = document.createElement("div");
      div.className = "usb-hint-code";
      div.textContent = h;
      usbHints.appendChild(div);
    });

    const isInstalling = Boolean(usb.installing);
    const needsSetup = Boolean(usb.supported_os && (usb.needs_install || usb.needs_modprobe));
    if (btnInstallAndroidUsb) {
      btnInstallAndroidUsb.classList.toggle("hidden", !needsSetup && !isInstalling);
      btnInstallAndroidUsb.disabled = isInstalling;
      if (isInstalling) {
        btnInstallAndroidUsb.textContent = "Đang cài...";
      } else if (usb.needs_install) {
        btnInstallAndroidUsb.textContent = `Cài gói (${distro.name || "Linux"})`;
      } else {
        btnInstallAndroidUsb.textContent = "Nạp cam ảo";
      }
    }
    btnStartAndroidUsb.disabled = isInstalling;
    btnStopAndroidUsb.classList.toggle("hidden", !usb.running);
    btnStartAndroidUsb.textContent = usb.running ? "Khởi động lại USB" : "Bật USB Cam";
  }

  async function fetchCamerasInfo() {
    try {
      const r = await fetch("/api/cameras");
      if (r.ok) renderCamerasInfo(await r.json());
    } catch (_) {}
  }

  function openCamPopover() {
    resPopover.classList.add("hidden");
    camPopover.classList.remove("hidden");
    btnCamSource.setAttribute("aria-expanded", "true");
    fetchCamerasInfo();
    clearInterval(camPollTimer);
    camPollTimer = setInterval(fetchCamerasInfo, 1800);
  }

  function closeCamPopover() {
    camPopover.classList.add("hidden");
    btnCamSource.setAttribute("aria-expanded", "false");
    clearInterval(camPollTimer);
    camPollTimer = null;
  }

  btnCamSource.addEventListener("click", () => {
    if (camPopover.classList.contains("hidden")) openCamPopover();
    else closeCamPopover();
  });

  document.querySelectorAll("[data-cam-tab]").forEach((tab) => {
    tab.addEventListener("click", async () => {
      const target = tab.dataset.camTab;
      document.querySelectorAll("[data-cam-tab]").forEach((t) => t.classList.toggle("active", t === tab));
      document.querySelectorAll("[data-cam-pane]").forEach((p) => p.classList.toggle("hidden", p.dataset.camPane !== target));
      if (target === "phone") {
        const resp = await sendControl("phone_server", "start");
        if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
        else fetchCamerasInfo();
      } else {
        fetchCamerasInfo();
      }
    });
  });

  btnRefreshCams.addEventListener("click", async () => {
    const resp = await sendControl("refresh_cameras", "1");
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
    else fetchCamerasInfo();
  });

  btnUsePhoneWeb.addEventListener("click", async () => {
    const resp = await sendControl("camera_source", "phone_web");
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
  });

  btnStopPhoneSrv.addEventListener("click", async () => {
    const resp = await sendControl("phone_server", "stop");
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
  });

  btnConnectUrl.addEventListener("click", async () => {
    const u = camUrlInput.value.trim();
    if (!u) {
      showToast("Nhập URL luồng camera (ví dụ http://192.168.1.x:8080/video)");
      return;
    }
    const resp = await sendControl("camera_source", `url:${u}`);
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
    closeCamPopover();
  });

  camUrlInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") btnConnectUrl.click();
  });

  if (btnInstallAndroidUsb) {
    btnInstallAndroidUsb.addEventListener("click", async () => {
      const resp = await sendControl("camera_source", "android_usb_install");
      if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
    });
  }

  btnStartAndroidUsb.addEventListener("click", async () => {
    const resp = await sendControl("camera_source", `android_usb:${usbFacingSel.value}`);
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
  });

  btnStopAndroidUsb.addEventListener("click", async () => {
    const resp = await sendControl("camera_source", "android_usb_stop");
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
  });

  // ==================== Resolution Selector & Custom Popover ====================
  function syncResolutionDropdown(camW, camH) {
    if (!camW || !camH) return;
    const key = `${camW}x${camH}`;
    camResLabel.textContent = `${camW}×${camH}`;
    if (key === lastCamRes) return;
    lastCamRes = key;

    if (!resPopover.classList.contains("hidden")) return;

    let opt = Array.from(resSelect.options).find((o) => o.value === key);
    if (!opt) {
      const prevDyn = resSelect.querySelector('option[data-dynamic="1"]');
      if (prevDyn) prevDyn.remove();
      opt = document.createElement("option");
      opt.value = key;
      opt.dataset.dynamic = "1";
      opt.textContent = PRESET_LABELS[key] || `${camW}×${camH} (Tùy chỉnh)`;
      const customOpt = resSelect.querySelector('option[value="custom"]');
      resSelect.insertBefore(opt, customOpt);
    }
    resSelect.value = key;
    resWidthInput.value = String(camW);
    resHeightInput.value = String(camH);
  }

  function openCustomResPopover() {
    resPopover.classList.remove("hidden");
    resWidthInput.focus();
    resWidthInput.select();
  }

  function closeCustomResPopover() {
    resPopover.classList.add("hidden");
    if (lastCamRes && Array.from(resSelect.options).some((o) => o.value === lastCamRes)) {
      resSelect.value = lastCamRes;
    }
  }

  resSelect.addEventListener("change", () => {
    const val = resSelect.value;
    if (val === "custom") {
      openCustomResPopover();
      return;
    }
    resPopover.classList.add("hidden");
    sendControl("resolution", val);
  });

  function applyCustomResolution() {
    const w = parseInt(resWidthInput.value, 10);
    const h = parseInt(resHeightInput.value, 10);
    if (!Number.isFinite(w) || !Number.isFinite(h) || w < 160 || w > 3840 || h < 120 || h > 2160) {
      showToast("Nhập Rộng (160–3840) và Cao (120–2160) hợp lệ");
      return;
    }
    resPopover.classList.add("hidden");
    sendControl("resolution", `${w}x${h}`);
  }

  btnApplyCustomRes.addEventListener("click", applyCustomResolution);
  btnCloseCustomRes.addEventListener("click", closeCustomResPopover);
  [resWidthInput, resHeightInput].forEach((inp) => {
    inp.addEventListener("keydown", (e) => {
      if (e.key === "Enter") applyCustomResolution();
      if (e.key === "Escape") closeCustomResPopover();
    });
  });

  document.addEventListener("click", (e) => {
    if (!resPopover.classList.contains("hidden") && !resControl.contains(e.target)) {
      closeCustomResPopover();
    }
    if (!camPopover.classList.contains("hidden") && !camControl.contains(e.target)) {
      closeCamPopover();
    }
  });

  // ==================== Top Bar Controls ====================
  document.querySelectorAll("[data-mode-btn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.modeBtn;
      stage.dataset.mode = mode;
      document.querySelectorAll("[data-mode-btn]").forEach((b) => b.classList.toggle("active", b === btn));
      sendControl("mode", mode);
    });
  });

  document.querySelectorAll("[data-engine-btn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const engine = btn.dataset.engineBtn;
      document.querySelectorAll("[data-engine-btn]").forEach((b) => b.classList.toggle("active", b === btn));
      sendControl("engine", engine);
    });
  });

  btnFaceExpr.addEventListener("click", () => sendControl("toggle", "face_expr"));
  btnDebug.addEventListener("click", () => sendControl("toggle", "debug"));
  btnCalib.addEventListener("click", () => sendControl("calibrate", "1"));
  btnSnap.addEventListener("click", () => sendControl("snapshot", "1"));
  btnExitPreview.addEventListener("click", () => sendControl("preview", ""));
  btnTopExitPreview.addEventListener("click", () => sendControl("preview", ""));

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!camPopover.classList.contains("hidden")) {
        closeCamPopover();
      } else if (!resPopover.classList.contains("hidden")) {
        closeCustomResPopover();
      } else if (lastManualMemeId) {
        sendControl("preview", "");
      }
    }
  });

  // ==================== Pose Grid ====================
  function matchesFilter(meme, trainedCounts) {
    if (currentFilter === "all") return true;
    if (currentFilter === "trained") return (trainedCounts[meme.id] || 0) >= 5;
    if (currentFilter === "other") {
      return !["Cử Chỉ 1 Tay", "1 Tay + Mặt", "2 Tay", "Biểu Cảm Mặt"].includes(meme.category);
    }
    return meme.category === currentFilter;
  }

  function renderGrid(trainedCounts, activeId) {
    const items = catalog.filter((m) => matchesFilter(m, trainedCounts));
    memeGrid.innerHTML = "";

    items.forEach((m) => {
      const idx = String(catalog.indexOf(m) + 1).padStart(2, "0");
      const cnt = trainedCounts[m.id] || 0;
      const isThisPreview = lastManualMemeId === m.id;

      const cell = document.createElement("article");
      cell.className = "pose-cell" + (activeId === m.id ? " is-live" : "");
      cell.dataset.memeId = m.id;

      cell.innerHTML = `
        <div class="cell-top">
          <img class="cell-thumb" src="/${m.file}" alt="${m.name}" loading="lazy" />
          <div class="cell-meta">
            <div class="cell-index-row">
              <span class="cell-num">#${idx}</span>
              <span class="cell-cat">${m.category}</span>
              ${cnt >= 5 ? `<span class="cell-trained">${cnt} mẫu</span>` : ""}
            </div>
            <div class="cell-name">${m.name}</div>
          </div>
        </div>
        <p class="cell-pose">${m.pose_vi}</p>
        <div class="cell-actions">
          <button class="cell-btn btn-teach" data-act="record">Dạy 2 giây</button>
          <button class="cell-btn ${isThisPreview ? "btn-preview-active" : ""}" data-act="preview">${isThisPreview ? "Tắt xem thử" : "Xem thử"}</button>
          ${cnt > 0 ? `<button class="cell-btn btn-clear" data-act="clear" title="Xóa mẫu đã dạy">Xóa</button>` : ""}
        </div>
      `;

      cell.querySelector('[data-act="record"]').addEventListener("click", () => sendControl("record", m.id));
      cell.querySelector('[data-act="preview"]').addEventListener("click", () => {
        sendControl("preview", lastManualMemeId === m.id ? "" : m.id);
      });
      const clr = cell.querySelector('[data-act="clear"]');
      if (clr) clr.addEventListener("click", () => sendControl("clear_train", m.id));

      memeGrid.appendChild(cell);
    });
  }

  // ==================== Live SSE State Sync ====================
  function updateShowcase(state) {
    lastState = state;

    if (state.pack_id && state.pack_id !== activePackId) {
      syncPackFromServer(state.pack_id);
      return;
    }

    if (state.brand_name && brandName) {
      brandName.textContent = state.brand_name;
    }

    syncCalibrationPrompt(state);

    const manualId = state.manual_meme_id || null;
    const shownId = manualId || state.active_meme_id;
    const isPreview = Boolean(manualId);
    const info = shownId ? catalogById[shownId] : null;
    const idleMeta = state.idle !== undefined ? state.idle : (activePackMeta ? activePackMeta.idle : null);

    if (state.mode && stage.dataset.mode !== state.mode) {
      stage.dataset.mode = state.mode;
      document.querySelectorAll("[data-mode-btn]").forEach((b) => b.classList.toggle("active", b.dataset.modeBtn === state.mode));
    }
    if (state.engine) {
      document.querySelectorAll("[data-engine-btn]").forEach((b) => b.classList.toggle("active", b.dataset.engineBtn === state.engine));
    }

    const dbgOn = Boolean(state.debug);
    btnDebug.classList.toggle("active", dbgOn);
    btnDebug.setAttribute("aria-pressed", String(dbgOn));
    debugChips.classList.toggle("hidden", !dbgOn);

    if (typeof state.face_expressions === "boolean") {
      btnFaceExpr.classList.toggle("active", state.face_expressions);
      btnFaceExpr.setAttribute("aria-pressed", String(state.face_expressions));
    }

    fpsPill.textContent = `${Math.round(state.fps || 0)} fps`;
    syncResolutionDropdown(state.cam_w, state.cam_h);
    if (state.camera_label) {
      camSourceLabel.textContent = state.camera_label;
    }

    const locked = Boolean(shownId);
    liveLed.classList.toggle("is-live", locked || Boolean(state.job));
    camCard.classList.toggle("triggered", locked);
    stage.classList.toggle("has-meme", locked);
    const idleTally = idleMeta ? `Mặc định · ${idleMeta.name}` : "Chờ tư thế";
    vfTallyTag.textContent = isPreview ? "Đang xem thử" : (locked ? "Đã khóa dáng" : idleTally);

    statusText.textContent = state.toast || state.reason || "Đang chờ tạo dáng tay, cơ thể hoặc cầm ly...";
    statusDot.classList.toggle("active", locked);
    holdFill.style.width = `${Math.round((state.hold_progress || 0) * 100)}%`;

    if (dbgOn) {
      dbgHands.textContent = `Tay: ${state.hands}`;
      dbgGesture.textContent = `Cử chỉ: ${state.ml_gestures || "—"}`;
      dbgGesture.classList.toggle("chip-active", Boolean(state.gesture_active));
      if (dbgEmotion) dbgEmotion.textContent = `Cảm xúc: ${state.top_emotion || "—"}${state.is_talking ? " (nói)" : ""}`;
      if (dbgAU) dbgAU.textContent = `AU: ${state.active_aus || "—"}`;
      if (state.uses_phone) {
        const cupTag = `Ly:${state.cups || 0}${state.cup_held ? "✓" : ""}`;
        const phTag = `ĐT:${state.phones || 0}${state.phone_held ? "✓" : ""}`;
        dbgCup.textContent = `${cupTag} ${phTag}`;
      } else {
        dbgCup.textContent = `Ly: ${state.cups || 0}${state.cup_held ? " (đang cầm)" : ""}`;
      }
      dbgRaw.textContent = `Thô: ${state.raw_meme_id || "—"} (${Math.round((state.confidence || 0) * 100)}%)`;
    }

    if (state.job) {
      jobOverlay.classList.remove("hidden");
      jobOverlay.classList.toggle("prep", state.job.phase === "prep");
      jobBadge.textContent = state.job.phase === "prep" ? "Chuẩn bị" : "Đang ghi mẫu";
      jobTitle.textContent = state.job.title;
      jobSub.textContent = state.job.subtitle;
      jobFill.style.width = `${Math.round((state.job.progress || 0) * 100)}%`;
    } else {
      jobOverlay.classList.add("hidden");
    }

    btnExitPreview.classList.toggle("hidden", !isPreview);
    btnTopExitPreview.classList.toggle("hidden", !isPreview);

    if (info) {
      memeCard.classList.remove("is-idle");
      memeCard.classList.add("active-lock");
      memeIdle.classList.add("hidden");
      memeImg.classList.remove("hidden");

      if (shownId !== lastShownMemeId) {
        memeImg.style.animation = "none";
        memeImg.src = `/${info.file}`;
        void memeImg.offsetWidth;
        memeImg.style.animation = "";
      }

      memeTitle.textContent = info.name;
      memeCategory.textContent = info.category;
      memeCategory.classList.remove("hidden");
      memePoseDesc.textContent = info.pose_vi;

      if (isPreview) {
        memeSourceBadge.textContent = "Xem thử";
        memeSourceBadge.className = "print-source src-preview";
        memeConfTag.textContent = "";
      } else if (state.source === "personal") {
        memeSourceBadge.textContent = "Mô hình cá nhân";
        memeSourceBadge.className = "print-source src-personal";
        memeConfTag.textContent = `${Math.round((state.confidence || 0) * 100)}%`;
      } else {
        memeSourceBadge.textContent = "Nhận diện tự động";
        memeSourceBadge.className = "print-source src-auto";
        memeConfTag.textContent = `${Math.round((state.confidence || 0) * 100)}%`;
      }
    } else if (idleMeta && idleMeta.file) {
      memeCard.classList.add("is-idle");
      memeCard.classList.remove("active-lock");
      memeIdle.classList.add("hidden");
      memeImg.classList.remove("hidden");
      const idleSrc = `/${idleMeta.file}`;
      if (lastShownMemeId !== "__idle__" || !memeImg.src.endsWith(idleSrc)) {
        memeImg.src = idleSrc;
      }
      memeTitle.textContent = idleMeta.name || "Mặc định";
      memeCategory.textContent = idleMeta.category || "Mặc Định";
      memeCategory.classList.remove("hidden");
      memePoseDesc.textContent = idleMeta.pose_vi || "";
      memeSourceBadge.textContent = "Mặc định";
      memeSourceBadge.className = "print-source";
      memeConfTag.textContent = "";
    } else {
      memeCard.classList.add("is-idle");
      memeCard.classList.remove("active-lock");
      memeImg.classList.add("hidden");
      memeIdle.classList.remove("hidden");
      memeTitle.textContent = "Chờ tạo dáng";
      memeCategory.classList.add("hidden");
      memePoseDesc.textContent = (activePackMeta && activePackMeta.description) ||
        "Hỗ trợ 15 tư thế tay/cơ thể/cầm ly + 6 biểu cảm mặt (EmotiEffLib + LibreFace AU, tự khóa khi đang nói chuyện).";
      memeSourceBadge.textContent = "Sẵn sàng";
      memeSourceBadge.className = "print-source";
      memeConfTag.textContent = "";
    }

    const trainedCounts = state.trained_counts || {};
    window.__lastTrainedCounts = trainedCounts;
    const trainedSig = JSON.stringify(trainedCounts);
    const manualChanged = manualId !== lastManualMemeId;
    lastManualMemeId = manualId;

    if (trainedSig !== lastTrainedSig || manualChanged) {
      lastTrainedSig = trainedSig;
      renderGrid(trainedCounts, shownId);
    } else if (shownId !== lastShownMemeId) {
      document.querySelectorAll(".pose-cell").forEach((el) => {
        el.classList.toggle("is-live", el.dataset.memeId === shownId);
      });
    }

    lastShownMemeId = shownId || (idleMeta ? "__idle__" : null);
  }

  async function init() {
    try {
      const rp = await fetch("/api/packs");
      if (rp.ok) packs = await rp.json();
    } catch (_) {}

    let initState = null;
    try {
      const st = await (await fetch("/api/state")).json();
      if (st && Object.keys(st).length) initState = st;
    } catch (_) {}

    const initPackId = (initState && initState.pack_id) || (packs[0] && packs[0].id) || "classic";
    activePackId = initPackId;
    renderPackSelect();

    const res = await fetch("/api/catalog");
    const initCat = await res.json();
    const initMeta = packs.find((p) => p.id === initPackId) || null;
    applyPackData(initPackId, initCat, initMeta);

    if (initState) updateShowcase(initState);

    const es = new EventSource("/events");
    es.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (data && Object.keys(data).length) updateShowcase(data);
      } catch (_) {}
    };
    es.onerror = () => {
      statusText.textContent = "Đang kết nối lại server cục bộ...";
    };
  }

  init();
})();
