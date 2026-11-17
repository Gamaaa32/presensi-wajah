/* PresensiWajah kiosk: webcam -> JPEG frame -> POST /api/recognize about once per second.
 * Plain JavaScript, no framework. Text from the server is always written with textContent. */
"use strict";

(function () {
  const SEND_WIDTH = 640;          // frame width sent to the server (PRD section 5 rule 1)
  const JPEG_QUALITY = 0.8;
  const FRAME_INTERVAL_MS = 1000;  // one frame per second, but never before the previous reply
  const IDLE_INTERVAL_MS = 2000;   // slower while there is no session or the model is loading
  const RETRY_INTERVAL_MS = 2000;  // after a failed request
  const REQUEST_TIMEOUT_MS = 10000;
  const HEALTH_INTERVAL_MS = 5000;
  const TODAY_INTERVAL_MS = 5000;
  const TOAST_MS = 4000;
  const TIME_ZONE = "Asia/Jakarta";

  const $ = (id) => document.getElementById(id);
  const els = {
    video: $("video"), wrap: $("video-wrap"), box: $("face-box"), boxLabel: $("face-label"),
    camMsg: $("camera-message"), camTitle: $("camera-message-title"), camText: $("camera-message-text"),
    camRetry: $("camera-retry"),
    badge: $("model-badge"), badgeText: $("model-badge-text"), clock: $("clock"),
    sessionPill: $("session-pill"), sessionName: $("session-name"), sessionMeta: $("session-meta"),
    greeting: $("greeting"), headline: $("headline"), heroSub: $("hero-sub"),
    statusCard: $("status-card"), statusText: $("status-text"), statusName: $("status-name"),
    statusNim: $("status-nim"), rowDistance: $("row-distance"), rowModel: $("row-model"),
    rowConfirm: $("row-confirm"), bars: $("bars"), legend: document.querySelectorAll(".legend li"),
    attCount: $("attendance-count"), attList: $("attendance-list"),
    toast: $("toast"), toastTitle: $("toast-title"), toastText: $("toast-text"),
  };

  const app = {
    config: { model: "", detector: "", threshold: 0.3, confirm_frames: 3 },
    session: null,
    members: [],
    camera: "starting",     // "starting" | "ok" | "error"
    modelError: null,
    sent: { w: SEND_WIDTH, h: 360 },  // size of the last frame sent (for mapping the face box)
    confirmingName: null,
    barCount: 0,
    toastTimer: null,
  };

  const canvas = document.createElement("canvas");
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const numberFormat = new Intl.NumberFormat("id-ID", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const fmt = (n) => numberFormat.format(n);

  /* ---------- clock and greeting (Jakarta time, WIB) ---------- */

  function jakartaTime(date) {
    return date.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", hour12: false, timeZone: TIME_ZONE });
  }

  function tickClock() {
    const now = new Date();
    const day = now.toLocaleDateString("id-ID", { day: "numeric", month: "short", year: "numeric", timeZone: TIME_ZONE });
    els.clock.textContent = `${day} · ${jakartaTime(now)} WIB`;
    const hour = Number(jakartaTime(now).slice(0, 2));
    const part = hour < 11 ? "pagi" : hour < 15 ? "siang" : hour < 18 ? "sore" : "malam";
    els.greeting.textContent = `Selamat ${part},`;
  }

  /* ---------- small helpers ---------- */

  async function fetchJson(url, options, timeoutMs) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs || REQUEST_TIMEOUT_MS);
    try {
      const response = await fetch(url, Object.assign({ signal: controller.signal }, options));
      return response;
    } finally {
      clearTimeout(timer);
    }
  }

  function detectorLabel(name) {
    const labels = { opencv: "OpenCV", retinaface: "RetinaFace", yunet: "YuNet" };
    return labels[name] || name;
  }

  /* ---------- model badge (header) ---------- */

  function setBadge(kind, text) {
    els.badge.dataset.kind = kind;
    els.badgeText.textContent = text;
  }

  async function refreshHealth() {
    try {
      const response = await fetchJson("/api/health", undefined, 4000);
      const health = await response.json();
      app.modelError = health.model_error || null;
      if (health.model_ready) setBadge("good", "Model siap");
      else if (health.model_error) setBadge("bad", "Model gagal dimuat");
      else setBadge("warn", "Memuat model…");
    } catch (err) {
      setBadge("bad", "Server terputus");
    }
  }

  /* ---------- hero, session and attendance list ---------- */

  function renderHero() {
    const session = app.session;
    const frames = app.config.confirm_frames;
    els.heroSub.textContent = `Kehadiran tercatat setelah wajah yang sama dikenali pada ${frames} frame berturut-turut.`;
    if (session) {
      els.sessionPill.textContent = "DIBUKA";
      els.sessionPill.dataset.kind = "open";
      els.sessionName.textContent = session.name;
      els.sessionMeta.textContent = `Dibuka ${session.started_at.slice(11, 16)} WIB`;
      els.headline.textContent = "SILAKAN BERDIRI DI DEPAN KAMERA";
    } else {
      els.sessionPill.textContent = "TUTUP";
      els.sessionPill.dataset.kind = "closed";
      els.sessionName.textContent = "Belum ada sesi";
      els.sessionMeta.textContent = "Admin perlu membuka sesi absensi.";
      els.headline.textContent = "SESI BELUM DIBUKA";
    }
  }

  function renderAttendance() {
    els.attList.replaceChildren();
    if (!app.session) {
      els.attCount.textContent = "";
      const li = document.createElement("li");
      li.className = "empty";
      li.textContent = "Belum ada sesi aktif.";
      els.attList.appendChild(li);
      return;
    }
    const present = app.members.filter((m) => m.time).length;
    els.attCount.textContent = `${present} dari ${app.members.length} anggota`;
    if (app.members.length === 0) {
      const li = document.createElement("li");
      li.className = "empty";
      li.textContent = "Belum ada anggota terdaftar.";
      els.attList.appendChild(li);
      return;
    }
    for (const member of app.members) {
      const li = document.createElement("li");
      const who = document.createElement("span");
      who.className = "who";
      who.textContent = member.name;
      const when = document.createElement("span");
      if (member.time) {
        when.className = "when good";
        when.textContent = member.time.slice(0, 5);
      } else if (member.name === app.confirmingName) {
        when.className = "when warn";
        when.textContent = "Konfirmasi…";
      } else {
        when.className = "when none";
        when.textContent = "Belum";
      }
      li.append(who, when);
      els.attList.appendChild(li);
    }
  }

  function buildBars() {
    const count = app.config.confirm_frames;
    if (count === app.barCount) return;
    app.barCount = count;
    els.bars.replaceChildren();
    for (let i = 0; i < count; i++) els.bars.appendChild(document.createElement("span"));
  }

  function setBars(filled) {
    [...els.bars.children].forEach((bar, i) => bar.classList.toggle("on", i < filled));
  }

  async function refreshToday() {
    try {
      const response = await fetchJson("/api/kiosk/today", undefined, 4000);
      if (!response.ok) return;
      const data = await response.json();
      app.config = data.config;
      app.session = data.session;
      app.members = data.members;
      buildBars();
      els.rowModel.textContent = `${app.config.model} + ${detectorLabel(app.config.detector)}`;
      renderHero();
      renderAttendance();
    } catch (err) {
      /* the header badge already shows when the server is unreachable */
    }
  }

  /* ---------- status card, legend, face box ---------- */

  function highlightLegend(key) {
    els.legend.forEach((li) => li.classList.toggle("active", li.dataset.key === key));
  }

  function hideBox() {
    els.box.hidden = true;
  }

  function drawBox(area, kind, label) {
    if (!area) return hideBox();
    const scale = els.wrap.clientWidth / app.sent.w;
    const x = (app.sent.w - (area.x + area.w)) * scale;  // the preview is mirrored, so mirror the box too
    const y = area.y * scale;
    Object.assign(els.box.style, {
      left: `${x}px`, top: `${y}px`, width: `${area.w * scale}px`, height: `${area.h * scale}px`,
    });
    els.box.dataset.kind = kind;
    els.box.classList.toggle("label-inside", y < 40);
    els.boxLabel.textContent = label;
    els.box.hidden = false;
  }

  /* One place that decides what the status card shows. */
  function showStatus(view) {
    els.statusCard.dataset.state = view.state;
    els.statusText.textContent = view.text;
    els.statusName.textContent = view.name || "";  // a person's name (big)
    els.statusNim.textContent = view.nim ? `NIM ${view.nim}` : view.detail || "";  // NIM, or a short explanation
    const threshold = app.config.threshold;
    if (view.distance === undefined) els.rowDistance.textContent = `— (batas < ${fmt(threshold)})`;
    else els.rowDistance.textContent = `${fmt(view.distance)} ${view.matched ? "<" : "≥"} ${fmt(threshold)}`;
    const frames = app.config.confirm_frames;
    els.rowConfirm.textContent = `${view.count || 0} dari ${frames}`;
    setBars(view.count || 0);
    highlightLegend(view.legend || null);
    if (!view.area) hideBox();
  }

  const MESSAGE_VIEWS = {
    starting: { state: "neutral", text: "Menunggu kamera…" },
    loading: { state: "warn", text: "Model sedang dimuat…", detail: "Mohon tunggu beberapa detik." },
    modelError: { state: "bad", text: "Model gagal dimuat", detail: "Hubungi admin (lihat log server)." },
    noSession: { state: "neutral", text: "Sesi absensi belum dibuka", detail: "Minta admin membuka sesi." },
    noFace: { state: "neutral", text: "Wajah tidak terdeteksi", detail: "Berdirilah di depan kamera.", legend: "noface" },
    serverDown: { state: "bad", text: "Server tidak merespons", detail: "Mencoba menghubungi lagi…" },
  };

  function handleResult(r) {
    app.confirmingName = null;
    // A session may have been opened or closed since the last list refresh.
    if ((r.status === "no_session") === Boolean(app.session)) refreshToday();

    switch (r.status) {
      case "no_session":
        showStatus(MESSAGE_VIEWS.noSession);
        break;
      case "no_face":
        showStatus(MESSAGE_VIEWS.noFace);
        break;
      case "unknown":
        showStatus({
          state: "bad", text: "Tidak dikenal", detail: "Wajah tidak cocok dengan anggota terdaftar.",
          distance: r.distance, matched: false, area: r.area, legend: "unknown",
        });
        drawBox(r.area, "unknown", "Tidak dikenal");
        break;
      case "confirming":
        app.confirmingName = r.name;
        showStatus({
          state: "info", text: "Mengonfirmasi identitas…", name: r.name, nim: r.nim,
          distance: r.distance, matched: true, count: r.count, area: r.area,
        });
        drawBox(r.area, "confirming", `${r.name} · ${r.count}/${app.config.confirm_frames}`);
        break;
      case "recognized":
        showStatus({
          state: "good", text: r.recorded ? "Absensi tercatat" : "Sudah tercatat di sesi ini",
          name: r.name, nim: r.nim, distance: r.distance, matched: true, count: r.count, area: r.area, legend: "recorded",
        });
        drawBox(r.area, "recorded", `${r.name} ✓`);
        if (r.recorded) {
          showToast("Absensi tercatat", `${r.name} · ${jakartaTime(new Date())} WIB`);
          refreshToday();
        }
        break;
      default:
        break;
    }
    renderAttendance(); // also moves the "Konfirmasi…" label to the person currently being confirmed
  }

  function showToast(title, text) {
    els.toastTitle.textContent = title;
    els.toastText.textContent = text;
    els.toast.hidden = false;
    clearTimeout(app.toastTimer);
    app.toastTimer = setTimeout(() => { els.toast.hidden = true; }, TOAST_MS);
  }

  /* ---------- camera ---------- */

  function showCameraMessage(title, text, canRetry) {
    if (!title) {
      els.camMsg.hidden = true;
      return;
    }
    els.camTitle.textContent = title;
    els.camText.textContent = text;
    els.camRetry.hidden = !canRetry;
    els.camMsg.hidden = false;
  }

  function cameraFailed(title, text, canRetry) {
    app.camera = "error";
    hideBox();
    showCameraMessage(title, text, canRetry);
    showStatus({ state: "bad", text: title, detail: text });
  }

  async function startCamera() {
    app.camera = "starting";
    showCameraMessage("Menyalakan kamera…", "Izinkan akses kamera jika browser menanyakannya.", false);
    showStatus(MESSAGE_VIEWS.starting);

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      // Browsers only expose the camera on localhost or HTTPS.
      cameraFailed(
        "Kamera tidak tersedia",
        "Browser hanya mengizinkan kamera di localhost atau HTTPS. Buka halaman ini lewat http://localhost:8000.",
        false,
      );
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      els.video.srcObject = stream;
      await new Promise((resolve) => {
        if (els.video.videoWidth) resolve();
        else els.video.addEventListener("loadedmetadata", resolve, { once: true });
      });
      await els.video.play().catch(() => {});
      els.wrap.style.aspectRatio = `${els.video.videoWidth} / ${els.video.videoHeight}`;
      stream.getVideoTracks().forEach((track) =>
        track.addEventListener("ended", () =>
          cameraFailed("Kamera terputus", "Periksa kabel atau aplikasi lain yang memakai kamera, lalu coba lagi.", true),
        ),
      );
      app.camera = "ok";
      showCameraMessage(null);
      showStatus(MESSAGE_VIEWS.noFace);
      frameLoop();
    } catch (err) {
      const name = err && err.name;
      if (name === "NotAllowedError" || name === "SecurityError" || name === "PermissionDeniedError") {
        cameraFailed(
          "Izin kamera ditolak",
          "Izinkan akses kamera lewat ikon gembok di address bar browser, lalu tekan Coba lagi.",
          true,
        );
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError" || name === "OverconstrainedError") {
        cameraFailed("Kamera tidak ditemukan", "Pastikan webcam terpasang, lalu tekan Coba lagi.", true);
      } else if (name === "NotReadableError" || name === "TrackStartError") {
        cameraFailed("Kamera sedang dipakai aplikasi lain", "Tutup aplikasi yang memakai kamera, lalu tekan Coba lagi.", true);
      } else {
        cameraFailed("Kamera tidak dapat dinyalakan", "Tekan Coba lagi. Jika tetap gagal, muat ulang halaman.", true);
      }
    }
  }

  /* ---------- frame loop ---------- */

  function captureFrame() {
    const vw = els.video.videoWidth;
    const vh = els.video.videoHeight;
    if (!vw || !vh) return Promise.resolve(null);
    canvas.width = SEND_WIDTH;
    canvas.height = Math.round((SEND_WIDTH * vh) / vw);
    canvas.getContext("2d").drawImage(els.video, 0, 0, canvas.width, canvas.height);
    app.sent = { w: canvas.width, h: canvas.height };
    return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", JPEG_QUALITY));
  }

  /* Sends one frame and shows the answer. Returns how long to wait before the next one. */
  async function sendFrame() {
    const blob = await captureFrame();
    if (!blob) return FRAME_INTERVAL_MS;
    const form = new FormData();
    form.append("frame", blob, "frame.jpg");
    const response = await fetchJson("/api/recognize", { method: "POST", body: form });
    if (response.status === 503) {
      hideBox();
      showStatus(app.modelError ? MESSAGE_VIEWS.modelError : MESSAGE_VIEWS.loading);
      return IDLE_INTERVAL_MS;
    }
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const result = await response.json();
    handleResult(result);
    return result.status === "no_session" ? IDLE_INTERVAL_MS : FRAME_INTERVAL_MS;
  }

  let loopRunning = false;

  async function frameLoop() {
    if (loopRunning) return;
    loopRunning = true;
    while (app.camera === "ok") {
      const started = performance.now();
      let interval;
      try {
        interval = await sendFrame();
      } catch (err) {
        hideBox();
        showStatus(MESSAGE_VIEWS.serverDown);
        interval = RETRY_INTERVAL_MS;
      }
      // Wait out the rest of the interval; a slow reply simply delays the next frame.
      await sleep(Math.max(0, interval - (performance.now() - started)));
    }
    loopRunning = false;
  }

  /* ---------- start ---------- */

  els.camRetry.addEventListener("click", startCamera);
  tickClock();
  setInterval(tickClock, 15000);
  refreshHealth();
  setInterval(refreshHealth, HEALTH_INTERVAL_MS);
  refreshToday();
  setInterval(refreshToday, TODAY_INTERVAL_MS);
  startCamera();
})();
