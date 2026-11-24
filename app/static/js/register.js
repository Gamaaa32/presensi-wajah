/* PresensiWajah admin: face registration (PRD section 7 F1).
 * Step 1 member data -> step 2 take 15-20 photos (5 poses, 4 photos each) -> step 3 done.
 * Photos can be taken with the button, or automatically: the server then also checks framing, light,
 * sharpness and identity. It cannot check the head direction, the smile or the glasses.
 * Plain JavaScript; text from the server is always written with textContent. */
"use strict";

(function () {
  const MAX_PHOTOS = 20;
  const MIN_PHOTOS = 15;
  const CAPTURE_MAX_WIDTH = 1280;  // gallery photos are kept at better quality than kiosk frames
  const JPEG_QUALITY = 0.92;
  const THUMB_WIDTH = 160;
  const NIM_PATTERN = /^[A-Za-z0-9]{3,20}$/;
  const POSES = [
    { label: "Menghadap lurus", hint: "Menghadap lurus ke kamera" },
    { label: "Menoleh sedikit ke kiri", hint: "Menoleh sedikit ke kiri" },
    { label: "Menoleh sedikit ke kanan", hint: "Menoleh sedikit ke kanan" },
    { label: "Tersenyum", hint: "Tersenyum" },
    { label: "Memakai kacamata (opsional)", hint: "Pakai kacamata (jika tidak berkacamata: menghadap lurus)" },
  ];
  const SHOTS_PER_POSE = 4;  // each pose is visited once (Keputusan v2.2)
  const GLASSES_POSE = POSES.length - 1;  // optional: automatic capture pauses before it
  // a small change per shot, so the 4 photos of a pose are not copies of each other
  const VARIATIONS = ["", "maju sedikit", "mundur sedikit", "dagu turun sedikit"];
  const COUNTDOWN_S = 3;             // when the pose changes
  const BETWEEN_SHOTS_MS = 1500;     // within the same pose
  const RETRY_MS = 700;              // after a frame that was not suitable
  const NO_PHOTO_TIMEOUT_MS = 45000; // give up and suggest the button
  const MAX_SERVER_FAILURES = 3;
  const PERSON_ICON =
    '<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">' +
    '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4.4 3.6-7 8-7s8 2.6 8 7"/></svg>';

  const $ = (id) => document.getElementById(id);
  const els = {
    stepper: $("stepper"), form: $("person-form"), formError: $("form-error"), name: $("name"), nim: $("nim"),
    consent: $("consent"), submit: $("form-submit"), cancel: $("form-cancel"),
    placeholder: $("capture-placeholder"), done: $("done-panel"), doneText: $("done-text"), nextPerson: $("next-person"),
    wrap: $("video-wrap"), video: $("video"), poseLabel: $("pose-label"),
    camMsg: $("camera-message"), camTitle: $("camera-message-title"), camText: $("camera-message-text"), camRetry: $("camera-retry"),
    banner: $("capture-banner"), finish: $("finish"), capture: $("capture"), auto: $("auto"),
    oval: $("oval"), countdown: $("countdown"), guide: $("guide"),
    progressText: $("progress-text"), progressBar: $("progress-bar"), poses: $("poses"),
    grid: $("photo-grid"), gridHint: $("grid-hint"),
    members: $("members"), membersCount: $("members-count"),
  };

  const app = {
    step: 1,
    person: null,      // {id, name, nim, photo_count, ...}
    count: 0,          // photos stored on the server for this person (active model)
    thumbs: [],        // thumbnails of photos taken during this visit (kept in the browser only)
    busy: false,
    stream: null,
    camera: "off",     // "off" | "starting" | "ok" | "error"
    pose: 0,           // index into POSES of the next photo
    shots: POSES.map(() => 0),  // photos per pose during this visit
    token: 0,          // changes with every member/visit; late replies of an older one are ignored
    inFlight: null,    // promise of the photo being processed
    auto: false,       // automatic capture is running
    members: [],
  };
  const canvas = document.createElement("canvas");

  /* ---------- API helper ---------- */

  async function api(path, options) {
    const response = await fetch(path, options);
    if (response.status === 401) {
      window.location.href = "/admin/login";
      throw new Error("unauthenticated");
    }
    let body = null;
    try {
      body = await response.json();
    } catch (err) {
      body = null;
    }
    return { ok: response.ok, status: response.status, body };
  }

  /* ---------- rendering ---------- */

  function setBanner(kind, text) {
    els.banner.className = `banner ${kind}`;
    els.banner.textContent = text;
  }

  function renderStepper() {
    els.stepper.querySelectorAll("li").forEach((li) => {
      const step = Number(li.dataset.step);
      li.classList.toggle("done", step < app.step || (app.step === 3 && step === 3));
      li.classList.toggle("current", step === app.step && app.step !== 3);
    });
  }

  function renderForm() {
    const locked = app.person !== null;
    els.name.readOnly = locked;
    els.nim.readOnly = locked;
    els.consent.disabled = locked;
    if (locked) {
      els.name.value = app.person.name;
      els.nim.value = app.person.nim;
      els.consent.checked = true;
    }
    els.submit.hidden = locked;
    els.cancel.hidden = !locked;
  }

  function renderPoses() {
    const full = app.count >= MAX_PHOTOS;
    els.poses.replaceChildren();
    POSES.forEach((pose, i) => {
      const done = full || app.shots[i] >= SHOTS_PER_POSE;
      const current = !full && i === app.pose;
      const li = document.createElement("li");
      li.className = current ? "current" : done ? "done" : "";
      const choose = document.createElement("button");
      choose.type = "button";
      choose.disabled = app.step !== 2 || full;
      choose.title = "Pilih pose ini";
      if (current) choose.setAttribute("aria-current", "step");
      const mark = document.createElement("span");
      mark.className = "mark";
      mark.textContent = current ? "›" : done ? "✓" : "○";
      const text = document.createElement("span");
      text.textContent = pose.label;
      const shots = document.createElement("span");
      shots.className = "shots";
      shots.textContent = `${Math.min(app.shots[i], SHOTS_PER_POSE)}/${SHOTS_PER_POSE}`;
      choose.append(mark, text, shots);
      choose.addEventListener("click", () => {
        app.pose = i;
        renderPoses();
        renderButtons();
      });
      li.appendChild(choose);
      els.poses.appendChild(li);
    });
    els.poseLabel.textContent = full ? "Foto sudah lengkap" : poseHint();
  }

  function poseHint() {
    const variation = VARIATIONS[app.shots[app.pose] % VARIATIONS.length];
    return POSES[app.pose].hint + (variation ? ` · ${variation}` : "");
  }

  /* After a saved photo: stay on the pose until it has 4 photos, then go to the next unfinished one. */
  function advancePose(takenPose) {
    app.shots[takenPose] += 1;
    if (app.pose !== takenPose || app.shots[takenPose] < SHOTS_PER_POSE) return;
    for (let step = 1; step < POSES.length; step++) {
      const candidate = (takenPose + step) % POSES.length;
      if (app.shots[candidate] < SHOTS_PER_POSE) {
        app.pose = candidate;
        return;
      }
    }
  }

  function renderGrid() {
    els.grid.replaceChildren();
    const fromBefore = app.count - app.thumbs.length;  // photos saved on earlier visits: shown as icons
    for (let i = 0; i < MAX_PHOTOS; i++) {
      const cell = document.createElement("div");
      if (i >= app.count) {
        cell.className = "cell empty";
      } else if (i < fromBefore) {
        cell.className = "cell";
        cell.innerHTML = PERSON_ICON;  // a constant, not server data
        cell.title = "Foto tersimpan sebelumnya";
      } else {
        cell.className = "cell";
        const img = document.createElement("img");
        img.src = app.thumbs[i - fromBefore];
        img.alt = `Foto ${i + 1}`;
        cell.appendChild(img);
      }
      els.grid.appendChild(cell);
    }
    if (app.count < MIN_PHOTOS) {
      els.gridHint.textContent = `Minimal ${MIN_PHOTOS} foto untuk menyelesaikan registrasi (kurang ${MIN_PHOTOS - app.count})`;
    } else if (app.count < MAX_PHOTOS) {
      els.gridHint.textContent = `Sudah cukup. Tambah sampai ${MAX_PHOTOS} foto untuk hasil terbaik.`;
    } else {
      els.gridHint.textContent = `Batas ${MAX_PHOTOS} foto tercapai.`;
    }
  }

  function renderCapture() {
    els.progressText.textContent = `${app.count} / ${MAX_PHOTOS} foto`;
    els.progressBar.style.width = `${Math.min(100, (app.count / MAX_PHOTOS) * 100)}%`;
    renderButtons();
    renderPoses();
    renderGrid();
  }

  function renderButtons() {
    const ready = app.step === 2 && app.camera === "ok" && app.count < MAX_PHOTOS;
    els.capture.disabled = !ready || app.busy || app.auto;
    els.auto.disabled = !ready;
    if (app.auto) els.auto.textContent = "Jeda";
    else if (app.pose === GLASSES_POSE && app.thumbs.length) els.auto.textContent = "Lanjut dengan kacamata";
    else els.auto.textContent = "Ambil otomatis";
    // while running automatically "Selesai" stays available; it waits for the photo being processed
    els.finish.disabled = !(app.step === 2 && (app.auto || !app.busy) && app.count >= MIN_PHOTOS);
    els.finish.textContent = app.count >= MIN_PHOTOS ? `Selesai (${app.count} foto)` : "Selesai";
  }

  function renderPanels() {
    els.placeholder.hidden = app.step !== 1;
    els.wrap.hidden = app.step !== 2;
    els.done.hidden = app.step !== 3;
  }

  function renderAll() {
    renderStepper();
    renderForm();
    renderPanels();
    renderCapture();
  }

  /* ---------- members table ---------- */

  function button(label, className, onClick, disabledReason) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `btn btn-sm ${className}`;
    b.textContent = label;
    if (disabledReason) {
      b.disabled = true;
      b.title = disabledReason;
    } else {
      b.addEventListener("click", onClick);
    }
    return b;
  }

  function renderMembers() {
    els.members.replaceChildren();
    els.membersCount.textContent = `${app.members.length} anggota`;
    if (app.members.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 5;
      td.className = "empty";
      td.textContent = "Belum ada anggota terdaftar.";
      tr.appendChild(td);
      els.members.appendChild(tr);
      return;
    }
    for (const person of app.members) {
      const tr = document.createElement("tr");
      const cells = [person.name, person.nim, `${person.photo_count} / ${MAX_PHOTOS}`, person.created_at.slice(0, 16)];
      for (const value of cells) {
        const td = document.createElement("td");
        td.textContent = value;
        tr.appendChild(td);
      }
      const actions = document.createElement("td");
      const wrap = document.createElement("div");
      wrap.className = "actions";
      if (person.photo_count < MAX_PHOTOS) {
        wrap.appendChild(button("Tambah foto", "btn-outline", () => enterCapture(person)));
      }
      wrap.appendChild(button("Registrasi ulang", "btn-outline", () => reRegister(person)));
      wrap.appendChild(
        button("Hapus", "btn-danger", () => deletePerson(person),
          person.has_attendance ? "Punya riwayat kehadiran, jadi tidak bisa dihapus. Gunakan Registrasi ulang." : null),
      );
      actions.appendChild(wrap);
      tr.appendChild(actions);
      els.members.appendChild(tr);
    }
  }

  async function loadMembers() {
    try {
      const res = await api("/api/persons");
      if (res.ok) {
        app.members = res.body;
        renderMembers();
      }
    } catch (err) {
      /* the next action will show the error */
    }
  }

  async function reRegister(person) {
    if (!(await window.Admin.resetFaces(person))) return;  // confirmation + DELETE live in admin.js (shared with the dashboard)
    await loadMembers();
    enterCapture({ ...person, photo_count: 0 });
  }

  async function deletePerson(person) {
    const result = await window.Admin.deletePerson(person);
    if (result === "deleted" && app.person && app.person.id === person.id) resetToStart();
    if (result !== "cancelled") await loadMembers();
  }

  /* ---------- step 1: member data ---------- */

  function showFormError(text) {
    els.formError.textContent = text;
    els.formError.hidden = !text;
  }

  function validationMessage(detail) {
    const fields = Array.isArray(detail) ? detail.map((d) => (d.loc || []).join(".")) : [];
    if (fields.some((f) => f.includes("consent"))) return "Centang persetujuan pemilik wajah.";
    if (fields.some((f) => f.includes("nim"))) return "NIM harus 3–20 huruf atau angka, tanpa spasi.";
    if (fields.some((f) => f.includes("name"))) return "Nama wajib diisi (maksimal 100 karakter).";
    return "Periksa kembali data anggota.";
  }

  async function submitPerson(event) {
    event.preventDefault();
    showFormError("");
    const name = els.name.value.trim();
    const nim = els.nim.value.trim();
    if (!name) return showFormError("Nama wajib diisi.");
    if (!NIM_PATTERN.test(nim)) return showFormError("NIM harus 3–20 huruf atau angka, tanpa spasi.");
    if (!els.consent.checked) return showFormError("Centang persetujuan pemilik wajah sebelum mengambil foto.");

    els.submit.disabled = true;
    try {
      const res = await api("/api/persons", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, nim, consent: true }),
      });
      if (res.status === 201) {
        await loadMembers();
        enterCapture(res.body);
      } else if (res.status === 409) {
        showFormError("NIM ini sudah terdaftar. Gunakan “Tambah foto” atau “Registrasi ulang” di daftar anggota di bawah.");
      } else if (res.status === 422) {
        showFormError(validationMessage(res.body && res.body.detail));
      } else {
        showFormError(`Gagal menyimpan data anggota (kode ${res.status}).`);
      }
    } catch (err) {
      if (err.message !== "unauthenticated") showFormError("Server tidak merespons. Periksa apakah server masih berjalan.");
    } finally {
      els.submit.disabled = false;
    }
  }

  /* ---------- step 2: camera and capture ---------- */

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

  function stopCamera() {
    if (app.stream) app.stream.getTracks().forEach((track) => track.stop());
    app.stream = null;
    els.video.srcObject = null;
    app.camera = "off";
  }

  function cameraFailed(title, text) {
    stopAuto("bad", "Pengambilan otomatis dijeda: kamera bermasalah.");
    stopCamera();
    app.camera = "error";
    showCameraMessage(title, text, true);
    renderCapture();
  }

  async function startCamera() {
    stopCamera();
    app.camera = "starting";
    showCameraMessage("Menyalakan kamera…", "Izinkan akses kamera jika browser menanyakannya.", false);
    renderCapture();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      cameraFailed("Kamera tidak tersedia", "Browser hanya mengizinkan kamera di localhost atau HTTPS. Buka lewat http://localhost:8000.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      if (app.step !== 2) {  // the admin left this step while the browser was asking for permission
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      app.stream = stream;
      els.video.srcObject = stream;
      await new Promise((resolve) => {
        if (els.video.videoWidth) resolve();
        else els.video.addEventListener("loadedmetadata", resolve, { once: true });
      });
      await els.video.play().catch(() => {});
      els.wrap.style.aspectRatio = `${els.video.videoWidth} / ${els.video.videoHeight}`;
      stream.getVideoTracks().forEach((track) =>
        track.addEventListener("ended", () => cameraFailed("Kamera terputus", "Periksa webcam, lalu tekan Coba lagi.")),
      );
      app.camera = "ok";
      showCameraMessage(null);
      renderCapture();
    } catch (err) {
      const name = err && err.name;
      if (name === "NotAllowedError" || name === "SecurityError" || name === "PermissionDeniedError") {
        cameraFailed("Izin kamera ditolak", "Izinkan akses kamera lewat ikon gembok di address bar browser, lalu tekan Coba lagi.");
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError" || name === "OverconstrainedError") {
        cameraFailed("Kamera tidak ditemukan", "Pastikan webcam terpasang, lalu tekan Coba lagi.");
      } else if (name === "NotReadableError" || name === "TrackStartError") {
        cameraFailed("Kamera sedang dipakai aplikasi lain", "Tutup aplikasi lain yang memakai kamera (mis. halaman absensi), lalu tekan Coba lagi.");
      } else {
        cameraFailed("Kamera tidak dapat dinyalakan", "Tekan Coba lagi. Jika tetap gagal, muat ulang halaman.");
      }
    }
  }

  async function checkModel() {
    try {
      const res = await fetch("/api/health");
      const health = await res.json();
      if (!health.model_ready) {
        setBanner("bad", health.model_error ? "Model wajah gagal dimuat. Lihat log server." : "Model wajah sedang dimuat, tunggu beberapa detik.");
      }
    } catch (err) {
      setBanner("bad", "Server tidak merespons.");
    }
  }

  /* Forget everything about the previous member/visit; replies still on their way are ignored. */
  function startVisit() {
    stopAuto();
    app.token += 1;
    app.busy = false;
    app.inFlight = null;
    app.thumbs = [];
    app.pose = 0;
    app.shots = POSES.map(() => 0);
  }

  function enterCapture(person) {
    app.person = person;
    startVisit();
    app.count = person.photo_count || 0;
    app.step = 2;
    showFormError("");
    setBanner("neutral", app.count ? `${app.count} foto sudah tersimpan sebelumnya. Lanjutkan.` : "Belum ada foto. Ikuti instruksi pose di atas video.");
    renderAll();
    checkModel();
    startCamera();
  }

  function makeThumbnail() {
    const thumb = document.createElement("canvas");
    thumb.width = THUMB_WIDTH;
    thumb.height = Math.round((THUMB_WIDTH * canvas.height) / canvas.width);
    thumb.getContext("2d").drawImage(canvas, 0, 0, thumb.width, thumb.height);
    return thumb.toDataURL("image/jpeg", 0.7);
  }

  /* Take one photo and send it. Resolves to {outcome, message}; outcome is one of
   * saved | rejected | loading | limit | gone | error | logout | stale | skip. Never throws. */
  function takePhoto(strict) {
    const vw = els.video.videoWidth;
    const vh = els.video.videoHeight;
    if (app.busy || !vw || !vh) return Promise.resolve({ outcome: "skip" });
    // Mark busy BEFORE encoding: toBlob is asynchronous, and a quick double click must not start
    // a second capture on the same canvas.
    app.busy = true;
    const token = app.token;
    app.inFlight = sendPhoto(strict, token, vw, vh).finally(() => {
      if (token !== app.token) return;
      app.busy = false;
      app.inFlight = null;
      renderButtons();
    });
    renderButtons();
    return app.inFlight;
  }

  async function sendPhoto(strict, token, vw, vh) {
    const pose = app.pose;
    const personId = app.person.id;
    const stale = () => token !== app.token;
    try {
      canvas.width = Math.min(CAPTURE_MAX_WIDTH, vw);
      canvas.height = Math.round((canvas.width * vh) / vw);
      canvas.getContext("2d").drawImage(els.video, 0, 0, canvas.width, canvas.height);  // not mirrored
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", JPEG_QUALITY));
      if (stale()) return { outcome: "stale" };
      if (!blob) return { outcome: "error", message: "Gagal mengambil gambar dari kamera. Coba lagi." };
      const form = new FormData();
      form.append("frame", blob, "frame.jpg");
      const res = await api(`/api/persons/${personId}/faces${strict ? "?strict=true" : ""}`, { method: "POST", body: form });
      if (stale()) return { outcome: "stale" };

      if (res.status === 201) {
        app.count = res.body.photo_count;
        app.thumbs.push(makeThumbnail());
        advancePose(pose);
        renderCapture();
        loadMembers();
        let text = `Foto ${app.count} tersimpan.`;
        if (app.count >= MAX_PHOTOS) text += ` Batas ${MAX_PHOTOS} foto tercapai, tekan Selesai.`;
        else if (app.count >= MIN_PHOTOS) text += " Sudah bisa menekan Selesai.";
        return { outcome: "saved", message: text, strict: res.body.strict === true };
      }
      if (res.status === 422 && res.body && res.body.detail && res.body.detail.message) {
        return { outcome: "rejected", message: res.body.detail.message };
      }
      if (res.status === 409) {
        app.count = MAX_PHOTOS;
        renderCapture();
        return { outcome: "limit", message: `Batas ${MAX_PHOTOS} foto sudah tercapai.` };
      }
      if (res.status === 503) return { outcome: "loading", message: "Model wajah sedang dimuat. Tunggu beberapa detik." };
      if (res.status === 404) return { outcome: "gone", message: "Anggota ini sudah tidak ada. Muat ulang halaman." };
      return { outcome: "error", message: `Gagal menyimpan foto (kode ${res.status}).` };
    } catch (err) {
      if (err.message === "unauthenticated") return { outcome: "logout" };
      return { outcome: stale() ? "stale" : "error", message: "Server tidak merespons. Coba lagi." };
    }
  }

  /* The manual button (and the Space key). */
  async function capture() {
    if (els.capture.disabled) return;
    setBanner("neutral", "Memeriksa foto…");
    const result = await takePhoto(false);
    if (result.outcome === "saved") setBanner("good", result.message);
    else if (result.outcome === "rejected") setBanner("bad", `Frame terakhir ditolak: ${result.message}`);
    else if (result.message && result.outcome !== "stale") setBanner("bad", result.message);
  }

  /* ---------- automatic capture ---------- */

  let autoRun = 0;       // identifies the running loop; an older loop stops as soon as this changes
  let audio = null;

  function showGuide(text) {
    els.guide.textContent = text || "";
    els.guide.hidden = !text;
  }

  function showCountdown(text) {
    els.countdown.textContent = text || "";
    els.countdown.hidden = !text;
  }

  /* Stop the loop. Without arguments it stops silently (member changed, finished). */
  function stopAuto(kind, text) {
    if (!app.auto) return;
    app.auto = false;
    autoRun += 1;
    showGuide("");
    showCountdown("");
    if (text) setBanner(kind, text);
    renderButtons();
  }

  /* A short beep and a green oval: the person may be looking sideways when the photo is taken. */
  function signalSaved() {
    els.oval.classList.add("ok");
    setTimeout(() => els.oval.classList.remove("ok"), 500);
    if (!audio) return;
    try {
      const tone = audio.createOscillator();
      const volume = audio.createGain();
      tone.frequency.value = 880;
      volume.gain.value = 0.08;
      tone.connect(volume).connect(audio.destination);
      tone.start();
      tone.stop(audio.currentTime + 0.12);
    } catch (err) {
      /* sound is a convenience only */
    }
  }

  async function autoLoop(run, glassesConfirmed) {
    const token = app.token;
    const alive = () => app.auto && run === autoRun && token === app.token && app.step === 2 && app.camera === "ok";
    const pause = async (ms) => {  // in small steps, so "Jeda" reacts at once
      const end = performance.now() + ms;
      while (alive() && performance.now() < end) await new Promise((resolve) => setTimeout(resolve, 100));
    };
    let announced = -1;  // pose the person has been counted down for
    let failures = 0;

    while (alive()) {
      if (app.count >= MAX_PHOTOS) return stopAuto("good", `${MAX_PHOTOS} foto lengkap. Tekan Selesai.`);
      if (app.pose === GLASSES_POSE && !glassesConfirmed) {
        return stopAuto("neutral", app.count >= MIN_PHOTOS
          ? "Pose utama selesai. Berkacamata? Pakai, lalu tekan “Lanjut dengan kacamata”. Kalau tidak, tekan Selesai."
          : "Pose utama selesai. Pakai kacamata lalu tekan “Lanjut dengan kacamata”, atau pilih pose lain untuk menambah foto.");
      }

      if (app.pose !== announced) {
        announced = app.pose;
        for (let second = COUNTDOWN_S; second > 0 && alive() && app.pose === announced; second--) {
          showGuide(poseHint());
          showCountdown(String(second));
          await pause(1000);
        }
        showCountdown("");
        if (app.pose !== announced) continue;  // another pose was chosen during the countdown
      } else {
        showGuide(poseHint());
        await pause(BETWEEN_SHOTS_MS);
      }

      const deadline = performance.now() + NO_PHOTO_TIMEOUT_MS;
      while (alive() && app.pose === announced) {
        const result = await takePhoto(true);
        if (!alive()) return;
        if (result.outcome === "saved") {
          failures = 0;
          setBanner("good", result.message);
          signalSaved();
          if (!result.strict) return stopAuto("bad", "Server belum memakai versi terbaru, jadi foto tidak dicek. Mulai ulang server, lalu muat ulang halaman.");
          break;
        }
        if (result.outcome === "limit" || result.outcome === "gone") return stopAuto("bad", result.message);
        if (result.outcome === "logout") return stopAuto();
        if (result.outcome === "rejected" || result.outcome === "loading") {
          failures = 0;
          showGuide(result.message);
        }
        if (result.outcome === "error" && ++failures >= MAX_SERVER_FAILURES) {
          return stopAuto("bad", `Pengambilan otomatis dijeda: ${result.message}`);
        }
        if (performance.now() > deadline) {
          return stopAuto("bad", `Dijeda: ${NO_PHOTO_TIMEOUT_MS / 1000} detik tanpa foto yang cocok. Perbaiki posisi atau cahaya, atau pakai tombol Ambil foto.`);
        }
        await pause(RETRY_MS);
      }
    }
  }

  function toggleAuto() {
    if (app.auto) return stopAuto("neutral", "Pengambilan otomatis dijeda.");
    if (els.auto.disabled) return;
    if (!audio && window.AudioContext) audio = new AudioContext();  // allowed here: this is a user click
    app.auto = true;
    autoRun += 1;
    setBanner("neutral", "Pengambilan otomatis berjalan. Ikuti instruksi di atas video.");
    renderButtons();
    autoLoop(autoRun, app.pose === GLASSES_POSE);  // starting on the glasses pose is the confirmation
  }

  /* ---------- step 3 and reset ---------- */

  async function finish() {
    if (els.finish.disabled) return;
    stopAuto();
    const token = app.token;
    if (app.inFlight) await app.inFlight;  // count the photo that is still being saved
    if (token !== app.token || app.step !== 2) return;
    stopCamera();
    app.step = 3;
    els.doneText.textContent =
      `${app.person.name} kini punya ${app.count} foto galeri dan langsung dikenali di halaman absensi.`;
    renderAll();
    loadMembers();
  }

  function resetToStart() {
    startVisit();
    stopCamera();
    app.person = null;
    app.count = 0;
    app.step = 1;
    els.form.reset();
    showFormError("");
    setBanner("neutral", "Belum ada foto.");
    renderAll();
    els.name.focus();
  }

  function cancelCapture() {
    if (app.step === 2 && app.count < MIN_PHOTOS) {
      const ok = window.confirm(
        `Baru ${app.count} dari minimal ${MIN_PHOTOS} foto. Foto yang sudah tersimpan tetap ada dan bisa dilanjutkan lewat “Tambah foto”. Berhenti sekarang?`,
      );
      if (!ok) return;
    }
    resetToStart();
  }

  /* ---------- start ---------- */

  els.form.addEventListener("submit", submitPerson);
  els.cancel.addEventListener("click", cancelCapture);
  els.nextPerson.addEventListener("click", resetToStart);
  els.capture.addEventListener("click", capture);
  els.auto.addEventListener("click", toggleAuto);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stopAuto("neutral", "Pengambilan otomatis dijeda karena tab tidak terlihat.");
  });
  els.finish.addEventListener("click", finish);
  els.camRetry.addEventListener("click", startCamera);
  document.addEventListener("keydown", (event) => {
    const typing = event.target.closest && event.target.closest("input, textarea, select, button");
    if (event.code === "Space" && app.step === 2 && !typing) {
      event.preventDefault();
      capture();
    }
  });

  renderAll();
  loadMembers().then(() => {
    // /admin/register?person=<id> opens "Tambah foto" for that member directly (used by the dashboard).
    const wanted = Number(new URLSearchParams(window.location.search).get("person"));
    const person = app.members.find((m) => m.id === wanted);
    if (person) enterCapture(person);
  });
})();
