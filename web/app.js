/* Meme Booth — Direction B (Indie Zine / Instant Photo Booth) Multi-Pack Controller */
(() => {
  const { t } = i18n;
  const PRIMARY_CATEGORIES = ["Facial expression", "One hand", "Hand + face", "Two hands"];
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
  let lastStripUrl = "";
  let lastStripCountdown = null;
  let lastStripCaptured = 0;
  let calibDismissed = false;
  let packSyncInFlight = false;
  let toastTimer = null;

  function isVideoFile(filePath) {
    return /\.(mp4|webm|mov|m4v)(\?|$)/i.test(filePath || "");
  }

  function isGifFile(filePath) {
    return /\.gif(\?|$)/i.test(filePath || "");
  }

  function assetUrl(item) {
    if (!item || !item.file) return "";
    const ver = item.width && item.height ? `?v=${item.width}x${item.height}` : "";
    return `/${item.file}${ver}`;
  }

  const PRESET_LABELS = {
    "640x360": "640×360 (360p)",
    "640x480": "640×480 (480p)",
    "960x540": "960×540 (540p)",
    "1280x720": "1280×720 (HD)",
    "1920x1080": "1920×1080 (Full HD)",
  };

  const CATEGORY_SHORT_LABELS = {
    "Facial expression": "Expressions",
    "One hand": "1 hand",
    "Hand + face": "Hand + face",
    "Two hands": "2 hands",
    "Objects (YOLO)": "Cup & phone",
  };

  const stage = document.getElementById("spatialStage");
  const camCard = document.getElementById("camCard");
  const brandName = document.getElementById("brandName");
  const packSelect = document.getElementById("packSelect");
  const liveLed = document.getElementById("liveLed");
  const vfTallyTag = document.getElementById("vfTallyTag");
  const camResLabel = document.getElementById("camResLabel");
  const camAngle = document.getElementById("camAngle");
  const camOrientBadge = document.getElementById("camOrientBadge");
  const btnRotCcw = document.getElementById("btnRotCcw");
  const btnRotCw = document.getElementById("btnRotCw");
  const btnQuickFlipH = document.getElementById("btnQuickFlipH");
  const btnQuickFlipV = document.getElementById("btnQuickFlipV");
  const memeCard = document.getElementById("memeCard");
  const memeImg = document.getElementById("memeImg");
  const memeVideo = document.getElementById("memeVideo");
  const memeIdle = document.getElementById("memeIdle");
  const memeCardP2 = document.getElementById("memeCardP2");
  const memeImgP2 = document.getElementById("memeImgP2");
  const memeTitleP2 = document.getElementById("memeTitleP2");
  const memeConfP2 = document.getElementById("memeConfP2");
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
  const btnDisconnectPhone = document.getElementById("btnDisconnectPhone");
  const btnStopPhoneSrv = document.getElementById("btnStopPhoneSrv");
  const camUrlInput = document.getElementById("camUrlInput");
  const btnConnectUrl = document.getElementById("btnConnectUrl");
  const usbStatusChips = document.getElementById("usbStatusChips");
  const usbInstallMsg = document.getElementById("usbInstallMsg");
  const usbHints = document.getElementById("usbHints");
  const usbDeviceSel = document.getElementById("usbDeviceSel");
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

  const vcamControl = document.getElementById("vcamControl");
  const btnVcam = document.getElementById("btnVcam");
  const vcamBtnLabel = document.getElementById("vcamBtnLabel");
  const vcamPopover = document.getElementById("vcamPopover");
  const vcamStateBadge = document.getElementById("vcamStateBadge");
  const vcamStatusChips = document.getElementById("vcamStatusChips");
  const vcamInstallMsg = document.getElementById("vcamInstallMsg");
  const vcamHints = document.getElementById("vcamHints");
  const vcamSize = document.getElementById("vcamSize");
  const vcamCustom = document.getElementById("vcamCustom");
  const vcamModeSel = document.getElementById("vcamModeSel");
  const vcamBlurChk = document.getElementById("vcamBlurChk");
  const vcamFlipChk = document.getElementById("vcamFlipChk");
  const vcamDebugChk = document.getElementById("vcamDebugChk");
  const btnSetupVcam = document.getElementById("btnSetupVcam");
  const btnToggleVcam = document.getElementById("btnToggleVcam");

  const fpsPill = document.getElementById("fpsPill");
  const fpsReadout = document.getElementById("fpsReadout");
  const customFpsLimit = document.getElementById("customFpsLimit");
  const fpsButtons = Array.from(document.querySelectorAll("[data-cv-fps]"));
  const backendButtons = Array.from(document.querySelectorAll("[data-backend]"));
  const backendStatus = document.getElementById("backendStatus");
  const backendHint = document.getElementById("backendHint");
  const npuToggle = document.getElementById("npuToggle");
  const npuLabel = document.getElementById("npuLabel");
  const npuHint = document.getElementById("npuHint");
  let pendingNpu = null;
  let pendingBackend = null;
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

  const optionsControl = document.getElementById("optionsControl");
  const btnOptions = document.getElementById("btnOptions");
  const optAlertDot = document.getElementById("optAlertDot");
  const optionsPopover = document.getElementById("optionsPopover");
  const optCalibBadge = document.getElementById("optCalibBadge");
  const pillFaceExpr = document.getElementById("pillFaceExpr");
  const pillTwoPeople = document.getElementById("pillTwoPeople");
  const lblTwoPeople = document.getElementById("lblTwoPeople");
  const pillDebug = document.getElementById("pillDebug");
  const pillAutoCapture = document.getElementById("pillAutoCapture");

  const captureControl = document.getElementById("captureControl");
  const captureSplit = document.getElementById("captureSplit");
  const btnCaptureMenu = document.getElementById("btnCaptureMenu");
  const capturePopover = document.getElementById("capturePopover");
  const btnSnapMenu = document.getElementById("btnSnapMenu");
  const lblStripAction = document.getElementById("lblStripAction");

  const btnFaceExpr = document.getElementById("btnFaceExpr");
  const btnTwoPeople = document.getElementById("btnTwoPeople");
  const btnSfx = document.getElementById("btnSfx");
  const btnDebug = document.getElementById("btnDebug");
  const btnCalib = document.getElementById("btnCalib");
  const btnStrip = document.getElementById("btnStrip");
  const btnSnap = document.getElementById("btnSnap");
  const delayButtons = document.querySelectorAll(".capture-delays [data-delay]");
  const btnAutoCapture = document.getElementById("btnAutoCapture");
  const captureNotice = document.getElementById("captureNotice");
  const stripOverlay = document.getElementById("stripOverlay");
  const stripFlash = document.getElementById("stripFlash");
  const stripShotTag = document.getElementById("stripShotTag");
  const stripCountdownNum = document.getElementById("stripCountdownNum");
  const btnCancelStrip = document.getElementById("btnCancelStrip");
  const stripModal = document.getElementById("stripModal");
  const stripPreviewImg = document.getElementById("stripPreviewImg");
  const stripDownloadLink = document.getElementById("stripDownloadLink");
  const btnCloseStripModal = document.getElementById("btnCloseStripModal");
  const btnShootStripAgain = document.getElementById("btnShootStripAgain");
  const guideDialog = document.getElementById("guideDialog");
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
      showToast(t("Could not send the command to the local server"));
    }
  }

  // ==================== First-Run Calibration Prompt ====================
  function syncCalibrationPrompt(state) {
    if (!state || typeof state.calibrated !== "boolean") return;
    const isCalibrated = state.calibrated;
    btnCalib.classList.toggle("zine-btn-lemon", !isCalibrated);
    if (btnOptions) btnOptions.classList.toggle("zine-btn-lemon", !isCalibrated);
    if (optAlertDot) optAlertDot.classList.toggle("hidden", isCalibrated);
    if (optCalibBadge) {
      optCalibBadge.classList.toggle("connected", isCalibrated);
      optCalibBadge.textContent = isCalibrated ? t("Calibrated") : t("Uncalibrated");
    }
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
    filterChips.innerHTML = "";

    const presentCats = [];
    const catDisplayMap = {};
    catalog.forEach((m) => {
      if (m.category_id && !presentCats.includes(m.category_id)) {
        presentCats.push(m.category_id);
        catDisplayMap[m.category_id] = m.category || m.category_id;
      }
    });

    const catTabLabel = (cat) => {
      if (CATEGORY_SHORT_LABELS[cat]) return t(CATEGORY_SHORT_LABELS[cat]);
      const display = catDisplayMap[cat];
      return display && display !== cat ? display : t(cat);
    };

    const tabs = [{ key: "all", label: t("All ({})", catalog.length) }];
    PRIMARY_CATEGORIES.forEach((cat) => {
      if (presentCats.includes(cat)) {
        tabs.push({ key: cat, label: catTabLabel(cat) });
      }
    });

    const extraCats = presentCats.filter((c) => !PRIMARY_CATEGORIES.includes(c));
    if (extraCats.length === 1) {
      const cat = extraCats[0];
      tabs.push({ key: cat, label: catTabLabel(cat) });
    } else if (extraCats.length > 1) {
      tabs.push({ key: "other", label: t("Body & cup") });
    }
    tabs.push({ key: "trained", label: t("Trained") });

    tabs.forEach((t) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "filter-tab" + (t.key === currentFilter ? " active" : "");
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
    if (packId !== activePackId) currentFilter = "all";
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
        ? t("{} guide", activePackMeta.name)
        : t("{} poses and expressions", catalog.length);
      indexTitle.textContent = heading;
    }
    rebuildFilterTabs();
    renderGrid(window.__lastTrainedCounts || {}, null);
  }

  async function syncPackFromServer(packId, language) {
    if (packSyncInFlight) return;
    packSyncInFlight = true;
    try {
      const languageChanged = language && language !== document.documentElement.lang;
      if (languageChanged) {
        packs = await (await fetch("/api/packs")).json();
      }
      const r = await fetch(`/api/catalog?pack=${encodeURIComponent(packId)}`);
      if (r.ok) {
        const newCat = await r.json();
        if (languageChanged) {
          i18n.apply(language);
          renderUpdateStatus();
          renderPackSelect();
          lastCamRes = "";
          resSelect.querySelector('option[data-dynamic="1"]')?.remove();
          if (camPollTimer) fetchCamerasInfo();
          if (vcamPollTimer) fetchVirtualCamInfo();
        }
        const meta = packs.find((p) => p.id === packId) || null;
        applyPackData(packId, newCat, meta);
        if (lastState) updateShowcase(lastState);
      }
    } catch (_) {
    } finally {
      packSyncInFlight = false;
    }
  }

  i18n.selector.addEventListener("change", async () => {
    const response = await sendControl("language", i18n.selector.value);
    if (!response?.language) i18n.selector.value = document.documentElement.lang;
  });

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
      localCamList.innerHTML = `<div class="res-pop-hint">${t("No local cameras found.")}</div>`;
    } else {
      locals.forEach((c) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cam-item" + (info.active_source === c.id ? " active" : "");
        const tag = c.virtual ? `${c.path} · ${t("Virtual")}` : c.path;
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
      phoneQrBox.textContent = t("Phone server off");
      phoneUrlText.textContent = t("Click this tab or the button below to enable HTTPS /phone");
    }
    btnDisconnectPhone.classList.toggle("hidden", !ph.stream_active);
    phoneConnBadge.classList.toggle("connected", Boolean(ph.connected));
    phoneConnBadge.textContent = ph.connected ? t("Connected · {} fps", ph.phone_fps || 0) : (ph.running ? t("Waiting for QR scan...") : t("Off"));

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
      sp.textContent = `${lbl}: ${ok ? "OK" : t("Missing")}`;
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
        btnInstallAndroidUsb.textContent = t("Installing...");
      } else if (usb.needs_install) {
        btnInstallAndroidUsb.textContent = t("Install packages ({})", distro.name || "Linux");
      } else {
        btnInstallAndroidUsb.textContent = t("Load virtual camera");
      }
    }
    const devices = usb.adb_devices || [];
    const deviceList = JSON.stringify([devices, usb.active_device_id, document.documentElement.lang]);
    if (usbDeviceSel.dataset.list !== deviceList) {
      const previous = usbDeviceSel.value;
      usbDeviceSel.dataset.list = deviceList;
      usbDeviceSel.replaceChildren();
      if (devices.length > 1) usbDeviceSel.add(new Option(t("Choose an Android phone"), ""));
      for (const device of devices) {
        const label = device.id === usb.active_device_id ? t("{} (active)", device.name) : device.name;
        usbDeviceSel.add(new Option(`${device.id} · ${label}`, device.id));
      }
      const selected = devices.some(d => d.id === previous) ? previous : usb.active_device_id;
      if (selected) usbDeviceSel.value = selected;
      usbDeviceSel.classList.toggle("hidden", devices.length === 0);
    }
    usbDeviceSel.disabled = isInstalling || devices.length < 2;
    btnStartAndroidUsb.disabled = isInstalling || (devices.length > 1 && !usbDeviceSel.value);
    btnStopAndroidUsb.classList.toggle("hidden", !usb.running);
    btnStartAndroidUsb.textContent = usb.running ? t("Restart USB camera") : t("Start USB camera");
  }

  async function fetchCamerasInfo() {
    try {
      const r = await fetch("/api/cameras");
      if (r.ok) renderCamerasInfo(await r.json());
    } catch (_) {}
  }

  function openCamPopover() {
    closeAllPopovers("cam");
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

  btnDisconnectPhone.addEventListener("click", async () => {
    const resp = await sendControl("phone_server", "disconnect");
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
  });

  btnStopPhoneSrv.addEventListener("click", async () => {
    const resp = await sendControl("phone_server", "stop");
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
  });

  btnConnectUrl.addEventListener("click", async () => {
    const u = camUrlInput.value.trim();
    if (!u) {
      showToast(t("Enter a camera stream URL (e.g. http://192.168.1.x:8080/video)"));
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

  usbDeviceSel.addEventListener("change", () => {
    btnStartAndroidUsb.disabled = !usbDeviceSel.value;
  });

  btnStartAndroidUsb.addEventListener("click", async () => {
    const resp = await sendControl("camera_source", `android_usb:${usbFacingSel.value}:${usbDeviceSel.value}`);
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
  });

  btnStopAndroidUsb.addEventListener("click", async () => {
    const resp = await sendControl("camera_source", "android_usb_stop");
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
  });

  // ==================== Virtual Camera Output Picker & Popover ====================
  let vcamPollTimer = null;

  function renderVirtualCamInfo(info) {
    if (!info || !vcamPopover) return;
    const running = Boolean(info.running);
    const installing = Boolean(info.installing);
    if (btnVcam) btnVcam.classList.toggle("is-broadcasting", running);
    if (vcamBtnLabel) vcamBtnLabel.textContent = running ? t("Virtual cam · ON") : t("Virtual cam");
    if (vcamStateBadge) {
      vcamStateBadge.classList.toggle("connected", running);
      vcamStateBadge.textContent = running
        ? t("LIVE · {} fps", Math.round(info.fps || 0))
        : (installing ? t("Setting up...") : t("Off"));
    }

    if (vcamStatusChips) {
      vcamStatusChips.innerHTML = "";
      const distro = info.distro || {};
      const osLabel = distro.name || info.os || "OS";
      const backendOk = Boolean(info.ready || running);
      const device = info.device || info.available_devices?.[0]?.path;
      const chips = [[osLabel, true]];
      if (info.backend && info.backend !== "none") chips.push([info.backend, backendOk]);
      if (device) chips.push([device, true]);
      chips.push([`${info.width || 1280}×${info.height || 720}`, true]);
      chips.forEach(([lbl, ok]) => {
        const sp = document.createElement("span");
        sp.className = "usb-chip" + (ok ? " ok" : "");
        sp.textContent = lbl;
        vcamStatusChips.appendChild(sp);
      });
    }

    if (vcamInstallMsg) {
      const stName = info.install_state || "idle";
      const msgTxt = info.install_message || info.error || "";
      if ((stName !== "idle" && msgTxt) || info.error) {
        vcamInstallMsg.textContent = msgTxt;
        vcamInstallMsg.classList.remove("hidden", "is-done", "is-error");
        if (stName === "done" && !info.error) vcamInstallMsg.classList.add("is-done");
        else if (stName === "error" || info.error) vcamInstallMsg.classList.add("is-error");
      } else {
        vcamInstallMsg.classList.add("hidden");
      }
    }

    if (vcamHints) {
      vcamHints.innerHTML = "";
      (info.hints || []).forEach((h) => {
        const div = document.createElement("div");
        div.className = "usb-hint-code";
        div.textContent = h;
        vcamHints.appendChild(div);
      });
    }

    const canResize = ["Windows", "Darwin"].includes(info.os);
    document.getElementById("vcamSizeRow").classList.toggle("hidden", !canResize);
    vcamSize.disabled = running || installing;
    if (vcamSize.disabled || !canResize) vcamCustom.classList.add("hidden");
    if (vcamCustom.classList.contains("hidden")) {
      const size = info.width + "x" + info.height;
      if (!info.output_auto && !Array.from(vcamSize.options).some(o => o.value === size)) {
        const custom = new Option(size.replace("x", " × "), size);
        custom.dataset.manual = "1";
        vcamSize.querySelector("[data-manual]")?.remove();
        vcamSize.add(custom, vcamSize.options.length - 1);
      }
      vcamSize.value = info.output_auto ? "auto" : size;
      vcamCustom.elements[0].value = info.width;
      vcamCustom.elements[1].value = info.height;
    }
    if (vcamModeSel && info.mode) vcamModeSel.value = info.mode;
    if (typeof info.blur_sides === "boolean") vcamBlurChk.checked = info.blur_sides;
    if (vcamFlipChk && typeof info.flip_output === "boolean") vcamFlipChk.checked = info.flip_output;
    if (vcamDebugChk && typeof info.show_debug === "boolean") vcamDebugChk.checked = info.show_debug;

    const needsSetup = Boolean(info.is_linux && (info.needs_install || info.needs_modprobe) && !running);
    if (btnSetupVcam) {
      btnSetupVcam.classList.toggle("hidden", !needsSetup && !installing);
      btnSetupVcam.disabled = installing;
      if (installing) {
        btnSetupVcam.textContent = t("Installing...");
      } else if (info.needs_install) {
        btnSetupVcam.textContent = t("Install v4l2loopback ({})", (info.distro && info.distro.name) || "Linux");
      } else {
        btnSetupVcam.textContent = t("Load virtual camera");
      }
    }

    if (btnToggleVcam) {
      btnToggleVcam.disabled = installing;
      btnToggleVcam.classList.toggle("zine-btn-lemon", !running);
      btnToggleVcam.classList.toggle("zine-btn-rec", running);
      btnToggleVcam.textContent = running ? t("Stop virtual camera") : t("Start virtual camera");
    }
  }

  async function fetchVirtualCamInfo() {
    try {
      const r = await fetch("/api/virtual_cam");
      if (r.ok) renderVirtualCamInfo(await r.json());
    } catch (_) {}
  }

  function positionVcamPopover() {
    if (vcamPopover.classList.contains("hidden")) return;
    const anchor = vcamControl.getBoundingClientRect();
    const left = Math.max(10, anchor.right - vcamPopover.offsetWidth);
    vcamPopover.style.left = (left - anchor.left) + "px";
  }
  window.addEventListener("resize", positionVcamPopover);

  function openVcamPopover() {
    if (!vcamPopover) return;
    closeAllPopovers("vcam");
    vcamPopover.classList.remove("hidden");
    positionVcamPopover();
    if (btnVcam) btnVcam.setAttribute("aria-expanded", "true");
    fetchVirtualCamInfo();
    clearInterval(vcamPollTimer);
    vcamPollTimer = setInterval(fetchVirtualCamInfo, 1600);
  }

  function closeVcamPopover() {
    if (!vcamPopover) return;
    vcamPopover.classList.add("hidden");
    vcamCustom.classList.add("hidden");
    if (btnVcam) btnVcam.setAttribute("aria-expanded", "false");
    clearInterval(vcamPollTimer);
    vcamPollTimer = null;
  }

  if (btnVcam) {
    btnVcam.addEventListener("click", () => {
      if (vcamPopover.classList.contains("hidden")) openVcamPopover();
      else closeVcamPopover();
    });
  }

  if (btnSetupVcam) {
    btnSetupVcam.addEventListener("click", async () => {
      const resp = await sendControl("virtual_cam", "setup");
      if (resp && resp.virtual_cam) renderVirtualCamInfo(resp.virtual_cam);
      else fetchVirtualCamInfo();
    });
  }

  if (btnToggleVcam) {
    btnToggleVcam.addEventListener("click", async () => {
      const resp = await sendControl("virtual_cam", "toggle");
      if (resp && resp.virtual_cam) renderVirtualCamInfo(resp.virtual_cam);
      else fetchVirtualCamInfo();
    });
  }

  async function applyVcamSize(size) {
    const resp = await sendControl("virtual_cam_resolution", size);
    vcamCustom.classList.add("hidden");
    if (resp?.virtual_cam) renderVirtualCamInfo(resp.virtual_cam);
  }

  vcamSize.addEventListener("change", () => {
    if (vcamSize.value === "custom") {
      vcamCustom.classList.remove("hidden");
      vcamCustom.elements[0].focus();
    } else {
      applyVcamSize(vcamSize.value);
    }
  });
  vcamCustom.addEventListener("submit", (event) => {
    event.preventDefault();
    applyVcamSize(vcamCustom.elements[0].value + "x" + vcamCustom.elements[1].value);
  });

  if (vcamModeSel) {
    vcamModeSel.addEventListener("change", async () => {
      const resp = await sendControl("virtual_cam_mode", vcamModeSel.value);
      if (resp && resp.virtual_cam) renderVirtualCamInfo(resp.virtual_cam);
    });
  }

  vcamBlurChk.addEventListener("change", async () => {
    const resp = await sendControl("virtual_cam_blur", vcamBlurChk.checked ? "1" : "0");
    if (resp?.virtual_cam) renderVirtualCamInfo(resp.virtual_cam);
    else fetchVirtualCamInfo();
  });

  if (vcamFlipChk) {
    vcamFlipChk.addEventListener("change", async () => {
      const resp = await sendControl("virtual_cam_flip", vcamFlipChk.checked ? "1" : "0");
      if (resp && resp.virtual_cam) renderVirtualCamInfo(resp.virtual_cam);
    });
  }

  if (vcamDebugChk) {
    vcamDebugChk.addEventListener("change", async () => {
      const resp = await sendControl("virtual_cam_debug", vcamDebugChk.checked ? "1" : "0");
      if (resp && resp.virtual_cam) renderVirtualCamInfo(resp.virtual_cam);
    });
  }

  // ==================== Resolution Selector & Custom Popover ====================
  function syncResolutionDropdown(camW, camH, rotation = 0) {
    if (!camW || !camH) return;
    const key = `${camW}x${camH}`;
    const swapped = rotation === 90 || rotation === 270;
    const dispW = swapped ? camH : camW;
    const dispH = swapped ? camW : camH;
    const label = `${dispW}×${dispH}`;
    if (stage.dataset.frameSize !== label) {
      stage.dataset.frameSize = label;
      stage.style.setProperty("--camera-ratio", dispW / dispH);
      stage.classList.toggle("portrait", dispH > dispW);
      camResLabel.textContent = label;
    }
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
      opt.textContent = PRESET_LABELS[key] || `${camW}×${camH} (${t("Custom")})`;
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
      showToast(t("Enter a valid width (160–3840) and height (120–2160)"));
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

  function syncBackend(state) {
    if (!state?.backend_preference) return;
    const gpuPhase = state.gpu_setup;
    const gpuBusy = ["runtime", "exporting", "loading"].includes(gpuPhase);
    const gpuReady = gpuPhase ? !["detecting", "unavailable"].includes(gpuPhase) : state.gpu_available;
    const choice = pendingBackend || (gpuBusy && state.gpu_target) || state.backend_preference;
    const busy = Boolean(pendingBackend || pendingNpu !== null || state.backend_switching || gpuBusy);
    const accelerator = state.apple_silicon ? t("Core ML") : t("NPU");
    const phase = state.npu_setup;
    const settingUp = ["preparing", "checking", "landmarks", "loading"].includes(phase);
    npuToggle.disabled = busy || settingUp || !state.npu_available;
    npuToggle.checked = pendingNpu ?? (settingUp || Boolean(state.npu_enabled));
    npuLabel.textContent = state.apple_silicon ? t("Use Core ML (experimental)") : t("Use NPU (experimental)");
    const progress = phase === "preparing" ? t("Preparing…") :
      phase === "checking" ? t("Model {} of {}", state.npu_setup_index, state.npu_setup_total) :
      phase === "landmarks" ? t("Testing hand and pose tracking…") :
      phase === "loading" ? t("Loading…") : "";
    const npuStatus = progress || (phase === "detecting" ? t("Detecting…") :
      !state.npu_available ? t("Unavailable") :
      state.npu_enabled ? t("Active models: {}", state.npu_models) :
      state.npu_models ? t("Eligible models: {}", state.npu_models) :
      phase === "failed" ? t("Retry setup") : t("Detected"));
    if (npuHint.textContent !== npuStatus) npuHint.textContent = npuStatus;
    for (const button of backendButtons) {
      const value = button.dataset.backend;
      button.disabled = busy || (!gpuReady && (value === "directml" || value === "full-gpu"));
      const pressed = String(choice === value);
      if (button.getAttribute("aria-pressed") !== pressed) button.setAttribute("aria-pressed", pressed);
    }
    const status = busy && !settingUp && !gpuBusy ? t("Switching…") :
      state.inference_backend === "full-gpu" ? t("Using Full GPU") :
      state.inference_backend === "directml" ? t("Using Hybrid") : t("Using CPU");
    if (backendStatus.textContent !== status) backendStatus.textContent = status;
    let hint = "";
    if (gpuPhase === "runtime") {
      hint = t("Setting up DirectML… You can keep using the booth.");
    } else if (gpuPhase === "exporting") {
      hint = t("Preparing face, hand and pose models for Full GPU…");
    } else if (gpuPhase === "loading") {
      hint = t("Loading GPU models…");
    } else if (gpuPhase === "failed" && !busy) {
      hint = t("GPU failed. Using CPU. Select a GPU mode to retry.");
    } else if (gpuPhase === "unsaved" && !busy) {
      hint = t("Could not save the AI processor setting. It applies to this session only.");
    } else if (settingUp) {
      hint = t("Testing {} in the background. You can keep using the booth.", accelerator);
    } else if (phase === "failed" && !state.npu_enabled) {
      hint = t("{} setup failed. Check the box to retry.", accelerator);
    } else if (phase === "unsaved" && state.npu_enabled) {
      hint = t("Could not save the AI processor setting. It applies to this session only.");
    } else if (!busy && state.npu_failed) {
      hint = t("{} stopped. Check the box to retry.", accelerator);
    } else if (!busy && state.gpu_failed) {
      hint = t("GPU failed. Using CPU. Select a GPU mode to retry.");
    } else if (gpuPhase === "detecting") {
      hint = t("Checking GPU compatibility…");
    } else if (gpuReady && !state.gpu_available && choice === "cpu") {
      hint = t("Select Hybrid or Full GPU to download and set up DirectML.");
    } else if (state.npu_available && !state.npu_models) {
      hint = t("Check the box to test models on {}. First setup may take a few minutes.", accelerator);
    } else if (state.gpu_supported && gpuPhase === "unavailable") {
      hint = t("No compatible DirectX 12 GPU detected.");
    } else if (choice === "full-gpu") {
      hint = t("Experimental. Tracks faces, hands and poses on GPU. May use more memory.");
    } else if (choice === "directml") {
      hint = t("CPU tracks faces, hands and poses. GPU runs object and expression models.");
    } else if (choice === "auto") {
      hint = t("Uses Hybrid when available, otherwise CPU.");
    } else if (gpuReady && !state.full_gpu_available) {
      hint = t("Select Full GPU to prepare tracking models on this device.");
    }
    if (backendHint.textContent !== hint) backendHint.textContent = hint;
    backendHint.classList.toggle("hidden", !hint);
  }

  npuToggle.addEventListener("change", async () => {
    pendingNpu = npuToggle.checked;
    syncBackend(lastState);
    const response = await sendControl("npu_enabled", pendingNpu ? "1" : "0");
    pendingNpu = null;
    syncBackend(response?.backend_preference ? response : lastState);
  });

  for (const button of backendButtons) {
    button.addEventListener("click", async () => {
      if (pendingBackend) return;
      pendingBackend = button.dataset.backend;
      syncBackend(lastState);
      const response = await sendControl("inference_backend", pendingBackend);
      pendingBackend = null;
      syncBackend(response?.backend_preference ? response : lastState);
    });
  }

  function syncFpsLimit(limit) {
    if (!Number.isFinite(limit)) return;
    let isPreset = false;
    for (const button of fpsButtons) {
      const selected = Number(button.dataset.cvFps) === limit;
      if (selected) isPreset = true;
      if (button.getAttribute("aria-pressed") !== String(selected)) {
        button.setAttribute("aria-pressed", String(selected));
      }
    }
    customFpsLimit.classList.toggle("hidden", isPreset);
    if (!isPreset) {
      const text = t("Custom limit of {} fps", limit);
      if (customFpsLimit.textContent !== text) customFpsLimit.textContent = text;
    }
  }

  function syncOrientationControls(rotation, mirror, flipV) {
    const rot = Number.isFinite(rotation) ? ((rotation % 360) + 360) % 360 : 0;
    if (camOrientBadge) {
      const angle = `${rot}°`;
      if (camAngle.textContent !== angle) {
        camAngle.textContent = angle;
        camOrientBadge.classList.toggle("active", rot !== 0);
        camOrientBadge.setAttribute("aria-disabled", String(rot === 0));
      }
    }
    if (typeof mirror === "boolean" && btnQuickFlipH) {
      btnQuickFlipH.classList.toggle("active", mirror);
      btnQuickFlipH.setAttribute("aria-pressed", String(mirror));
    }
    if (typeof flipV === "boolean" && btnQuickFlipV) {
      btnQuickFlipV.classList.toggle("active", flipV);
      btnQuickFlipV.setAttribute("aria-pressed", String(flipV));
    }
  }

  for (const [el, key, value] of [
    [camOrientBadge, "rotate", "0"],
    [btnRotCcw, "rotate", "ccw"],
    [btnRotCw, "rotate", "cw"],
    [btnQuickFlipH, "toggle", "mirror"],
    [btnQuickFlipV, "toggle", "flip_v"],
  ]) {
    if (!el) continue;
    el.addEventListener("click", async () => {
      if (el.getAttribute("aria-disabled") === "true") return;
      const response = await sendControl(key, value);
      if (response) syncOrientationControls(response.rotation, response.mirror, response.flip_v);
    });
  }

  for (const button of fpsButtons) {
    button.addEventListener("click", async () => {
      const response = await sendControl("cv_fps_limit", button.dataset.cvFps);
      syncFpsLimit(response?.cv_fps_limit);
    });
  }

  const updateButton = document.getElementById("btnUpdateCheck");
  const updateStatus = document.getElementById("updateStatus");
  const releaseLink = document.getElementById("releaseLink");
  let updateResult = null;

  function renderUpdateStatus() {
    if (!updateResult) return;
    const { status, current, latest } = updateResult;
    document.getElementById("currentVersion").textContent = current ? `v${current}` : "";
    releaseLink.classList.toggle("hidden", status !== "available");
    const messages = {
      checking: t("Checking GitHub…"),
      available: t("Meme Booth v{} is available.", latest),
      current: t("No newer release available."),
      unpublished: t("No public release yet."),
    };
    updateStatus.textContent = messages[status] || t("Could not check for updates. Try again later.");
  }

  updateButton.addEventListener("click", async () => {
    updateButton.disabled = true;
    updateResult = { status: "checking" };
    renderUpdateStatus();
    try {
      const response = await fetch("/api/update-check", { cache: "no-store" });
      updateResult = response.ok ? await response.json() : { status: "error" };
    } catch {
      updateResult = { status: "error" };
    } finally {
      updateButton.disabled = false;
      renderUpdateStatus();
      if (!optionsPopover.classList.contains("hidden")) {
        updateStatus.scrollIntoView({ block: "nearest" });
      }
    }
  });

  function positionOptionsPopover() {
    if (optionsPopover.classList.contains("hidden")) return;
    // The controls wrap onto a new row on narrow screens.
    const right = optionsControl.getBoundingClientRect().right;
    optionsPopover.style.right = `${Math.min(0, right - optionsPopover.offsetWidth - 12)}px`;
  }

  function closeOptionsPopover() {
    if (!optionsPopover) return;
    optionsPopover.classList.add("hidden");
    if (btnOptions) btnOptions.setAttribute("aria-expanded", "false");
  }

  function closeCapturePopover() {
    if (!capturePopover) return;
    capturePopover.classList.add("hidden");
    if (btnCaptureMenu) btnCaptureMenu.setAttribute("aria-expanded", "false");
  }

  function closeAllPopovers(except = null) {
    if (except !== "res" && !resPopover.classList.contains("hidden")) closeCustomResPopover();
    if (except !== "cam") closeCamPopover();
    if (except !== "vcam") closeVcamPopover();
    if (except !== "options") closeOptionsPopover();
    if (except !== "capture") closeCapturePopover();
  }

  function syncToggleItem(btn, pill, enabled) {
    if (!btn) return;
    const on = Boolean(enabled);
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-pressed", String(on));
    if (pill) pill.textContent = on ? t("ON") : t("OFF");
  }

  if (btnOptions && optionsPopover) {
    window.addEventListener("resize", positionOptionsPopover);
    btnOptions.addEventListener("click", () => {
      const opening = optionsPopover.classList.contains("hidden");
      closeAllPopovers("options");
      optionsPopover.classList.toggle("hidden", !opening);
      btnOptions.setAttribute("aria-expanded", String(opening));
      if (opening) {
        positionOptionsPopover();
        optionsPopover.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
    });
  }

  if (btnCaptureMenu && capturePopover) {
    btnCaptureMenu.addEventListener("click", () => {
      const opening = capturePopover.classList.contains("hidden");
      closeAllPopovers("capture");
      capturePopover.classList.toggle("hidden", !opening);
      btnCaptureMenu.setAttribute("aria-expanded", String(opening));
    });
  }

  const POPOVER_BINDINGS = [
    [resPopover, resControl, closeCustomResPopover],
    [camPopover, camControl, closeCamPopover],
    [vcamPopover, vcamControl, closeVcamPopover],
    [optionsPopover, optionsControl, closeOptionsPopover],
    [capturePopover, captureControl, closeCapturePopover],
  ];

  document.addEventListener("click", (e) => {
    for (const [pop, ctrl, closeFn] of POPOVER_BINDINGS) {
      if (pop && ctrl && !pop.classList.contains("hidden") && !ctrl.contains(e.target)) {
        closeFn();
      }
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
  if (btnTwoPeople) btnTwoPeople.addEventListener("click", () => sendControl("toggle", "two_people"));
  if (btnSfx) {
    btnSfx.addEventListener("click", () => {
      if (!window.MemeSfx) return;
      const on = window.MemeSfx.toggle();
      btnSfx.classList.toggle("active", on);
      btnSfx.setAttribute("aria-pressed", String(on));
      btnSfx.textContent = on ? t("SFX · ON") : t("SFX");
      showToast(on ? t("Soundboard: ON") : t("Soundboard: OFF"));
    });
  }
  btnDebug.addEventListener("click", () => sendControl("toggle", "debug"));
  btnCalib.addEventListener("click", () => {
    closeOptionsPopover();
    sendControl("calibrate", "1");
  });
  if (btnStrip) {
    btnStrip.addEventListener("click", () => {
      closeCapturePopover();
      const running = Boolean(lastState && lastState.strip && lastState.strip.active);
      sendControl("strip", running ? "cancel" : "start");
    });
  }
  if (btnCancelStrip) {
    btnCancelStrip.addEventListener("click", () => sendControl("strip", "cancel"));
  }
  if (btnCloseStripModal && stripModal) {
    btnCloseStripModal.addEventListener("click", () => stripModal.classList.add("hidden"));
  }
  if (btnShootStripAgain && stripModal) {
    btnShootStripAgain.addEventListener("click", () => {
      stripModal.classList.add("hidden");
      sendControl("strip", "start");
    });
  }
  if (stripModal) {
    stripModal.addEventListener("click", (e) => {
      if (e.target === stripModal) stripModal.classList.add("hidden");
    });
  }
  btnSnap.addEventListener("click", () => {
    const running = Boolean(lastState && lastState.strip && lastState.strip.active);
    if (running) {
      sendControl("strip", "cancel");
      return;
    }
    if (window.MemeSfx) window.MemeSfx.playShutter();
    sendControl("snapshot", "1");
  });
  if (btnSnapMenu) {
    btnSnapMenu.addEventListener("click", () => {
      closeCapturePopover();
      if (window.MemeSfx) window.MemeSfx.playShutter();
      sendControl("snapshot", "1");
    });
  }
  function syncCaptureDelay(delay) {
    if (!Number.isInteger(delay)) return;
    for (const button of delayButtons) {
      const pressed = String(Number(button.dataset.delay) === delay);
      if (button.getAttribute("aria-pressed") !== pressed) button.setAttribute("aria-pressed", pressed);
    }
  }

  for (const button of delayButtons) {
    button.addEventListener("click", async () => {
      const response = await sendControl("auto_capture_delay", button.dataset.delay);
      syncCaptureDelay(response?.auto_capture_delay);
    });
  }
  btnAutoCapture.addEventListener("click", () => sendControl("toggle", "auto_capture"));
  btnExitPreview.addEventListener("click", () => sendControl("preview", ""));
  btnTopExitPreview.addEventListener("click", () => sendControl("preview", ""));

  document.getElementById("btnGuide").addEventListener("click", () => {
    closeAllPopovers();
    guideDialog.showModal();
    renderGrid(window.__lastTrainedCounts || {}, lastShownMemeId);
  });
  document.getElementById("btnCloseGuide").addEventListener("click", () => guideDialog.close());

  window.addEventListener("keydown", (e) => {
    if (guideDialog.open) return; // Native Escape must not cancel a strip or preview.
    if (e.key === "Escape") {
      if (stripModal && !stripModal.classList.contains("hidden")) {
        stripModal.classList.add("hidden");
      } else if (lastState && lastState.strip && lastState.strip.active) {
        sendControl("strip", "cancel");
      } else if (optionsPopover && !optionsPopover.classList.contains("hidden")) {
        closeOptionsPopover();
      } else if (capturePopover && !capturePopover.classList.contains("hidden")) {
        closeCapturePopover();
      } else if (vcamPopover && !vcamPopover.classList.contains("hidden")) {
        closeVcamPopover();
      } else if (!camPopover.classList.contains("hidden")) {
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
      return !PRIMARY_CATEGORIES.includes(meme.category_id);
    }
    return meme.category_id === currentFilter;
  }

  function renderGrid(trainedCounts, activeId) {
    if (!guideDialog.open) return;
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
          <img class="cell-thumb" src="${assetUrl(m)}" alt="${m.name}" loading="lazy" />
          <div class="cell-meta">
            <div class="cell-index-row">
              <span class="cell-num">#${idx}</span>
              <span class="cell-cat">${m.category}</span>
              ${cnt >= 5 ? `<span class="cell-trained">${t("{} samples", cnt)}</span>` : ""}
            </div>
            <div class="cell-name">${m.name}</div>
          </div>
        </div>
        <p class="cell-pose">${m.pose}</p>
        <div class="cell-actions">
          <button class="cell-btn btn-teach" data-act="record">${t("Teach 2s")}</button>
          <button class="cell-btn ${isThisPreview ? "btn-preview-active" : ""}" data-act="preview">${isThisPreview ? t("Exit preview") : t("Preview")}</button>
          ${cnt > 0 ? `<button class="cell-btn btn-clear" data-act="clear" title="${t("Clear training samples")}">${t("Clear")}</button>` : ""}
        </div>
      `;

      cell.querySelector('[data-act="record"]').addEventListener("click", () => {
        guideDialog.close();
        sendControl("record", m.id);
      });
      cell.querySelector('[data-act="preview"]').addEventListener("click", () => {
        guideDialog.close();
        sendControl("preview", lastManualMemeId === m.id ? "" : m.id);
      });
      const clr = cell.querySelector('[data-act="clear"]');
      if (clr) clr.addEventListener("click", () => sendControl("clear_train", m.id));

      memeGrid.appendChild(cell);
    });
  }

  // ==================== Live SSE State Sync ====================
  function updateShowcase(state) {
    const prevStripActive = Boolean(lastState && lastState.strip && lastState.strip.active);
    lastState = state;

    if ((state.pack_id && state.pack_id !== activePackId) ||
        (state.language && state.language !== document.documentElement.lang)) {
      syncPackFromServer(state.pack_id || activePackId, state.language);
      return;
    }

    if (state.brand_name && brandName) {
      brandName.textContent = state.brand_name;
    }

    syncCalibrationPrompt(state);
    const enabled = Boolean(state.auto_capture);
    syncToggleItem(btnAutoCapture, pillAutoCapture, enabled);
    syncCaptureDelay(state.auto_capture_delay);
    if (captureSplit) captureSplit.classList.toggle("is-auto-on", enabled);
    const notice = i18n.captureNotice(state);
    if (captureNotice.textContent !== notice) captureNotice.textContent = notice;
    captureNotice.classList.toggle("hidden", !notice);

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
    syncToggleItem(btnDebug, pillDebug, dbgOn);
    debugChips.classList.toggle("hidden", !dbgOn);

    syncOrientationControls(state.rotation, state.mirror, state.flip_v);

    if (typeof state.face_expressions === "boolean") {
      syncToggleItem(btnFaceExpr, pillFaceExpr, state.face_expressions);
    }

    if (btnTwoPeople && typeof state.two_people === "boolean") {
      syncToggleItem(btnTwoPeople, pillTwoPeople, state.two_people);
      const pCnt = state.people_count || 0;
      if (lblTwoPeople) {
        lblTwoPeople.textContent = state.two_people && pCnt >= 2 ? t("2 people · {}", pCnt) : t("2 people");
      }
    }

    if (btnSfx && window.MemeSfx) {
      btnSfx.classList.toggle("active", window.MemeSfx.enabled);
      btnSfx.setAttribute("aria-pressed", String(window.MemeSfx.enabled));
      btnSfx.textContent = window.MemeSfx.enabled ? t("SFX · ON") : t("SFX");
    }

    // 4-Cut Photo Strip live overlay, SFX ticks & completion modal
    const strip = state.strip || null;
    const stripActive = Boolean(strip && strip.active);
    if (captureSplit) captureSplit.classList.toggle("is-busy", stripActive);
    if (btnSnap) btnSnap.textContent = stripActive ? t("Cancel 4-cut") : t("Take photo");
    if (btnStrip) btnStrip.classList.toggle("is-active-strip", stripActive);
    if (lblStripAction) lblStripAction.textContent = stripActive ? t("Cancel 4-cut") : t("4-cut strip (5s × 4)");
    if (stripOverlay) {
      stripOverlay.classList.toggle("hidden", !stripActive);
      if (stripActive) {
        if (stripShotTag) stripShotTag.textContent = t("4-CUT · Shot {}/{}", strip.shot_index || 1, strip.total_shots || 4);
        if (stripCountdownNum) stripCountdownNum.textContent = strip.flash ? "★" : String(Math.max(1, strip.countdown || 1));
        if (window.MemeSfx) {
          if ((strip.captured_count || 0) > lastStripCaptured) {
            window.MemeSfx.playShutter();
          } else if (!strip.flash && strip.countdown && strip.countdown !== lastStripCountdown) {
            window.MemeSfx.playTick();
          }
        }
        lastStripCountdown = strip.countdown;
        lastStripCaptured = strip.captured_count || 0;
      } else {
        lastStripCountdown = null;
        lastStripCaptured = 0;
      }
    }
    if (stripFlash) {
      stripFlash.classList.toggle("hidden", !(stripActive && strip.flash));
    }
    if (state.latest_strip_url && state.latest_strip_url !== lastStripUrl) {
      const hadPrev = lastStripUrl !== "";
      lastStripUrl = state.latest_strip_url;
      if (hadPrev || prevStripActive) {
        if (window.MemeSfx) window.MemeSfx.playComplete();
        if (stripPreviewImg) stripPreviewImg.src = state.latest_strip_url;
        if (stripDownloadLink) {
          stripDownloadLink.href = state.latest_strip_url;
          stripDownloadLink.download = state.latest_strip_name || "meme_strip.png";
        }
        if (guideDialog.open) guideDialog.close();
        if (stripModal) stripModal.classList.remove("hidden");
      }
    }

    const camFps = Math.round(state.fps || 0);
    const aiFps = Math.round(state.cv_fps || 0);
    const rates = `CAM ${camFps} · AI ${aiFps} fps`;
    const fpsLabel = dbgOn ? rates : `${camFps} fps`;
    if (fpsPill.textContent !== fpsLabel) fpsPill.textContent = fpsLabel;
    if (fpsReadout.textContent !== rates) fpsReadout.textContent = rates;
    syncFpsLimit(state.cv_fps_limit);
    syncBackend(state);
    syncResolutionDropdown(state.cam_w, state.cam_h, state.rotation || 0);
    if (state.camera_label) {
      camSourceLabel.textContent = state.camera_label;
    }
    if (typeof state.vcam_running === "boolean" && btnVcam) {
      btnVcam.classList.toggle("is-broadcasting", state.vcam_running);
      if (vcamBtnLabel) vcamBtnLabel.textContent = state.vcam_running ? t("Virtual cam · ON") : t("Virtual cam");
    }

    const locked = Boolean(shownId);
    liveLed.classList.toggle("is-live", locked || Boolean(state.job));
    camCard.classList.toggle("triggered", locked);
    stage.classList.toggle("has-meme", locked);
    const idleTally = idleMeta ? t("Default · {}", idleMeta.name) : t("Waiting for a pose");
    vfTallyTag.textContent = isPreview ? t("Previewing") : (locked ? t("Pose locked") : idleTally);

    statusText.textContent = state.toast || state.reason || t("Waiting for a pose...");
    statusDot.classList.toggle("active", locked);
    holdFill.style.width = `${Math.round((state.hold_progress || 0) * 100)}%`;

    if (dbgOn) {
      dbgHands.textContent = t("Hands: {}", state.hands);
      dbgGesture.textContent = t("Gesture: {}", state.ml_gestures || "—");
      dbgGesture.classList.toggle("chip-active", Boolean(state.gesture_active));
      if (dbgEmotion) dbgEmotion.textContent = t("Emotion: {}", state.top_emotion || "—") + (state.is_talking ? t(" (speaking)") : "");
      if (dbgAU) dbgAU.textContent = `AU: ${state.active_aus || "—"}`;
      if (state.uses_phone) {
        const cupTag = t("Cups: {}", state.cups || 0) + (state.cup_held ? "✓" : "");
        const phTag = t("Phones: {}", state.phones || 0) + (state.phone_held ? "✓" : "");
        dbgCup.textContent = `${cupTag} ${phTag}`;
      } else {
        dbgCup.textContent = t("Cups: {}", state.cups || 0) + (state.cup_held ? t(" (held)") : "");
      }
      dbgRaw.textContent = t("Raw: {} ({}%)", state.raw_meme_id || "—", Math.round((state.confidence || 0) * 100));
    }

    if (state.job) {
      jobOverlay.classList.remove("hidden");
      jobOverlay.classList.toggle("prep", state.job.phase === "prep");
      jobBadge.textContent = state.job.phase === "prep" ? t("Get ready") : t("Recording");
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

      const fileUrl = assetUrl(info);
      const isVid = isVideoFile(info.file);
      if (isVid && memeVideo) {
        memeImg.classList.add("hidden");
        memeVideo.classList.remove("hidden");
        if (shownId !== lastShownMemeId) {
          memeVideo.src = fileUrl;
          memeVideo.play().catch(() => {});
        }
      } else {
        if (memeVideo) {
          memeVideo.classList.add("hidden");
          memeVideo.pause();
        }
        memeImg.classList.remove("hidden");
        memeImg.classList.toggle("is-animated-fx", !isGifFile(info.file));
        if (shownId !== lastShownMemeId) {
          memeImg.style.animation = "none";
          memeImg.src = fileUrl;
          void memeImg.offsetWidth;
          memeImg.style.animation = "";
        }
      }

      if (shownId !== lastShownMemeId && window.MemeSfx) {
        window.MemeSfx.playMeme(activePackId, shownId, info.sfx_profile, {
          loop: Boolean(info.sfx_loop),
        });
      }

      memeTitle.textContent = info.name;
      memeCategory.textContent = info.category;
      memeCategory.classList.remove("hidden");
      memePoseDesc.textContent = info.pose;

      if (isPreview) {
        memeSourceBadge.textContent = t("Preview");
        memeSourceBadge.className = "print-source src-preview";
        memeConfTag.textContent = "";
      } else if (state.source === "personal") {
        memeSourceBadge.textContent = t("Personal model");
        memeSourceBadge.className = "print-source src-personal";
        memeConfTag.textContent = `${Math.round((state.confidence || 0) * 100)}%`;
      } else {
        memeSourceBadge.textContent = t("Auto detection");
        memeSourceBadge.className = "print-source src-auto";
        memeConfTag.textContent = `${Math.round((state.confidence || 0) * 100)}%`;
      }
    } else if (idleMeta && idleMeta.file) {
      if (window.MemeSfx && window.MemeSfx.stopLoop) {
        window.MemeSfx.stopLoop();
      }
      memeCard.classList.add("is-idle");
      memeCard.classList.remove("active-lock");
      memeIdle.classList.add("hidden");
      if (memeVideo) {
        memeVideo.classList.add("hidden");
        memeVideo.pause();
      }
      memeImg.classList.remove("hidden", "is-animated-fx");
      const idleSrc = assetUrl(idleMeta);
      if (lastShownMemeId !== "__idle__" || !memeImg.src.endsWith(idleSrc)) {
        memeImg.src = idleSrc;
      }
      memeTitle.textContent = idleMeta.name || t("Default");
      memeCategory.textContent = idleMeta.category || t("Default");
      memeCategory.classList.remove("hidden");
      memePoseDesc.textContent = idleMeta.pose || "";
      memeSourceBadge.textContent = t("Default");
      memeSourceBadge.className = "print-source";
      memeConfTag.textContent = "";
    } else {
      if (window.MemeSfx && window.MemeSfx.stopLoop) {
        window.MemeSfx.stopLoop();
      }
      memeCard.classList.add("is-idle");
      memeCard.classList.remove("active-lock");
      if (memeVideo) {
        memeVideo.classList.add("hidden");
        memeVideo.pause();
      }
      memeImg.classList.add("hidden");
      memeImg.classList.remove("is-animated-fx");
      memeIdle.classList.remove("hidden");
      memeTitle.textContent = t("Strike a pose");
      memeCategory.classList.add("hidden");
      memePoseDesc.textContent = (activePackMeta && activePackMeta.description) ||
        t("Try 21 hand, body and cup poses or 6 facial expressions. Facial detection pauses while you speak.");
      memeSourceBadge.textContent = t("Ready");
      memeSourceBadge.className = "print-source";
      memeConfTag.textContent = "";
    }

    // Person 2 mini-card inside Print Deck when 2-person mode detects P2's meme
    if (memeCardP2) {
      const p2Id = state.two_people && !isPreview ? state.secondary_meme_id : null;
      const p2Info = p2Id ? catalogById[p2Id] : null;
      if (p2Info) {
        memeCardP2.classList.remove("hidden");
        const p2Src = assetUrl(p2Info);
        if (memeImgP2 && !memeImgP2.src.endsWith(p2Src)) {
          memeImgP2.src = p2Src;
        }
        if (memeTitleP2) memeTitleP2.textContent = p2Info.name;
        if (memeConfP2) memeConfP2.textContent = `${Math.round((state.secondary_confidence || 0) * 100)}%`;
      } else {
        memeCardP2.classList.add("hidden");
      }
    }

    const trainedCounts = state.trained_counts || {};
    window.__lastTrainedCounts = trainedCounts;
    const trainedSig = JSON.stringify(trainedCounts);
    const manualChanged = manualId !== lastManualMemeId;
    lastManualMemeId = manualId;

    if (trainedSig !== lastTrainedSig || manualChanged) {
      lastTrainedSig = trainedSig;
      renderGrid(trainedCounts, shownId);
    } else if (guideDialog.open && shownId !== lastShownMemeId) {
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

    if (initState) {
      if (initState.latest_strip_url) lastStripUrl = initState.latest_strip_url;
      updateShowcase(initState);
    }

    const es = new EventSource("/events");
    es.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (data && Object.keys(data).length) updateShowcase(data);
      } catch (_) {}
    };
    es.onerror = () => {
      statusText.textContent = t("Reconnecting to local server...");
    };
  }

  init();
})();
