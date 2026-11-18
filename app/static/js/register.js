/* PresensiWajah admin: face registration (PRD section 7 F1).
 * Step 1 member data -> step 2 take 15-20 photos in 5 alternating poses -> step 3 done.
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
    banner: $("capture-banner"), finish: $("finish"), capture: $("capture"),
    progressText: $("progress-text"), progressBar: $("progress-bar"), poses: $("poses"),
    grid: $("photo-grid"), gridHint: $("grid-hint"),
    members: $("members"), membersCount: $("members-count"), logout: $("logout"),
  };

  const app = {
    step: 1,
    person: null,      // {id, name, nim, photo_count, ...}
    count: 0,          // photos stored on the server for this person (active model)
    thumbs: [],        // thumbnails of photos taken during this visit (kept in the browser only)
    busy: false,
    stream: null,
    camera: "off",     // "off" | "starting" | "ok" | "error"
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
    const next = app.count % POSES.length;  // pose for the next photo; poses alternate photo by photo
    const full = app.count >= MAX_PHOTOS;
    els.poses.replaceChildren();
    POSES.forEach((pose, i) => {
      const li = document.createElement("li");
      const mark = document.createElement("span");
      mark.className = "mark";
      const text = document.createElement("span");
      text.textContent = pose.label;
      if (full || i < next) {
        li.className = "done";
        mark.textContent = "✓";
      } else if (i === next) {
        li.className = "current";
        mark.textContent = "›";
      } else {
        mark.textContent = "○";
      }
      li.append(mark, text);
      els.poses.appendChild(li);
    });
    els.poseLabel.textContent = full ? "Foto sudah lengkap" : POSES[next].hint;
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
    els.capture.disabled = !(app.step === 2 && app.camera === "ok" && !app.busy && app.count < MAX_PHOTOS);
    els.finish.disabled = !(app.step === 2 && !app.busy && app.count >= MIN_PHOTOS);
    els.finish.textContent = app.count >= MIN_PHOTOS ? `Selesai (${app.count} foto)` : "Selesai";
    renderPoses();
    renderGrid();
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
    const ok = window.confirm(
      `Registrasi ulang ${person.name}?\n\nSemua ${person.photo_count} foto lama dihapus, lalu foto baru diambil. ` +
      "Riwayat kehadiran tetap tersimpan. Sampai foto baru diambil, anggota ini tidak dikenali di halaman absensi.",
    );
    if (!ok) return;
    try {
      const res = await api(`/api/persons/${person.id}/faces`, { method: "DELETE" });
      if (!res.ok) {
        window.alert(`Gagal menghapus foto lama (kode ${res.status}).`);
        return;
      }
      await loadMembers();
      enterCapture({ ...person, photo_count: 0 });
    } catch (err) {
      if (err.message !== "unauthenticated") window.alert("Server tidak merespons.");
    }
  }

  async function deletePerson(person) {
    const ok = window.confirm(`Hapus ${person.name} beserta semua fotonya?\n\nTindakan ini tidak bisa dibatalkan.`);
    if (!ok) return;
    try {
      const res = await api(`/api/persons/${person.id}`, { method: "DELETE" });
      if (res.status === 409) {
        window.alert("Anggota ini punya riwayat kehadiran, jadi tidak bisa dihapus. Gunakan Registrasi ulang untuk mengganti fotonya.");
      } else if (!res.ok) {
        window.alert(`Gagal menghapus (kode ${res.status}).`);
      } else if (app.person && app.person.id === person.id) {
        resetToStart();
      }
      await loadMembers();
    } catch (err) {
      if (err.message !== "unauthenticated") window.alert("Server tidak merespons.");
    }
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

  function enterCapture(person) {
    app.person = person;
    app.count = person.photo_count || 0;
    app.thumbs = [];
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

  async function capture() {
    if (els.capture.disabled || app.busy) return;
    const vw = els.video.videoWidth;
    const vh = els.video.videoHeight;
    if (!vw || !vh) return;
    // Mark busy BEFORE encoding: toBlob is asynchronous, and a quick double click must not start
    // a second capture on the same canvas.
    app.busy = true;
    setBanner("neutral", "Memeriksa foto…");
    renderCapture();
    try {
      canvas.width = Math.min(CAPTURE_MAX_WIDTH, vw);
      canvas.height = Math.round((canvas.width * vh) / vw);
      canvas.getContext("2d").drawImage(els.video, 0, 0, canvas.width, canvas.height);  // not mirrored
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", JPEG_QUALITY));
      if (!blob) {
        setBanner("bad", "Gagal mengambil gambar dari kamera. Coba lagi.");
        return;
      }
      const thumbnail = makeThumbnail();
      const form = new FormData();
      form.append("frame", blob, "frame.jpg");
      const res = await api(`/api/persons/${app.person.id}/faces`, { method: "POST", body: form });
      if (res.status === 201) {
        app.count = res.body.photo_count;
        app.thumbs.push(thumbnail);
        let text = `Foto ${app.count} tersimpan.`;
        if (app.count >= MAX_PHOTOS) text += ` Batas ${MAX_PHOTOS} foto tercapai, tekan Selesai.`;
        else if (app.count >= MIN_PHOTOS) text += " Sudah bisa menekan Selesai.";
        setBanner("good", text);
        loadMembers();
      } else if (res.status === 422 && res.body && res.body.detail && res.body.detail.message) {
        setBanner("bad", `Frame terakhir ditolak: ${res.body.detail.message}`);
      } else if (res.status === 409) {
        app.count = MAX_PHOTOS;
        setBanner("bad", `Batas ${MAX_PHOTOS} foto sudah tercapai.`);
      } else if (res.status === 503) {
        setBanner("bad", "Model wajah sedang dimuat. Tunggu beberapa detik lalu coba lagi.");
      } else if (res.status === 404) {
        setBanner("bad", "Anggota ini sudah tidak ada. Muat ulang halaman.");
      } else {
        setBanner("bad", `Gagal menyimpan foto (kode ${res.status}).`);
      }
    } catch (err) {
      if (err.message !== "unauthenticated") setBanner("bad", "Server tidak merespons. Coba lagi.");
    } finally {
      app.busy = false;
      renderCapture();
    }
  }

  /* ---------- step 3 and reset ---------- */

  function finish() {
    if (els.finish.disabled) return;
    stopCamera();
    app.step = 3;
    els.doneText.textContent =
      `${app.person.name} kini punya ${app.count} foto galeri dan langsung dikenali di halaman absensi.`;
    renderAll();
    loadMembers();
  }

  function resetToStart() {
    stopCamera();
    app.person = null;
    app.count = 0;
    app.thumbs = [];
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
  els.finish.addEventListener("click", finish);
  els.camRetry.addEventListener("click", startCamera);
  els.logout.addEventListener("click", async () => {
    stopCamera();
    await fetch("/api/auth/logout", { method: "POST" });
    window.location.href = "/admin/login";
  });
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
