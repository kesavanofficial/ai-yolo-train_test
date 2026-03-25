/**
 * YOLOv5 Annotation Tool — Canvas-based bounding box annotation
 */
(() => {
    "use strict";

    // ── Constants ─────────────────────────────────────────────
    const COLORS = [
        "#ef4444","#f97316","#eab308","#22c55e","#06b6d4",
        "#3b82f6","#8b5cf6","#ec4899","#f43f5e","#14b8a6",
    ];

    // ── DOM ───────────────────────────────────────────────────
    const canvas          = document.getElementById("canvas");
    const ctx             = canvas.getContext("2d");
    const canvasWrapper   = document.getElementById("canvasWrapper");
    const placeholder     = document.getElementById("canvasPlaceholder");
    const fileInput       = document.getElementById("fileInput");
    const uploadArea      = document.getElementById("uploadArea");
    const prevBtn         = document.getElementById("prevBtn");
    const nextBtn         = document.getElementById("nextBtn");
    const imageCounter    = document.getElementById("imageCounter");
    const imageInfo       = document.getElementById("imageInfo");
    const classInput      = document.getElementById("classInput");
    const addClassBtn     = document.getElementById("addClassBtn");
    const classList       = document.getElementById("classList");
    const activeClassSel  = document.getElementById("activeClass");
    const boxList         = document.getElementById("boxList");
    const boxCount        = document.getElementById("boxCount");
    const saveBtn         = document.getElementById("saveBtn");
    const refreshStats    = document.getElementById("refreshStats");
    const statsArea       = document.getElementById("statsArea");
    const prepareBtn      = document.getElementById("prepareBtn");
    const trainBtn        = document.getElementById("trainBtn");
    const trainLog        = document.getElementById("trainLog");
    const trainStatus     = document.getElementById("trainStatus");
    const toastContainer  = document.getElementById("toastContainer");

    // ── State ─────────────────────────────────────────────────
    let images       = [];
    let currentIdx   = -1;
    let classes      = [];
    let boxes        = [];     // { x1,y1,x2,y2, className } in ORIGINAL image px
    let curImg       = null;   // Image object
    let scale        = 1;
    let offX         = 0, offY = 0;
    let drawing      = false;
    let startX       = 0, startY = 0;
    let tempX        = 0, tempY  = 0;
    let trainPollId  = null;

    // ── Helpers ───────────────────────────────────────────────
    function toast(msg, type = "info") {
        const el = document.createElement("div");
        el.className = `toast ${type}`;
        el.textContent = msg;
        toastContainer.appendChild(el);
        setTimeout(() => { el.classList.add("fade-out"); el.addEventListener("animationend", () => el.remove()); }, 3200);
    }

    function colorFor(className) {
        const idx = classes.indexOf(className);
        return COLORS[idx % COLORS.length];
    }

    // ── Canvas coordinate helpers ─────────────────────────────
    function canvasRect() { return canvas.getBoundingClientRect(); }
    function mouseToCanvas(e) {
        const r = canvasRect();
        return { x: e.clientX - r.left, y: e.clientY - r.top };
    }
    function canvasToImg(cx, cy) {
        return { x: (cx - offX) / scale, y: (cy - offY) / scale };
    }
    function imgToCanvas(ix, iy) {
        return { x: ix * scale + offX, y: iy * scale + offY };
    }

    // ── Redraw ────────────────────────────────────────────────
    function redraw() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (!curImg) return;

        // Draw image
        ctx.drawImage(curImg, offX, offY, curImg.width * scale, curImg.height * scale);

        // Draw boxes
        boxes.forEach((b, i) => {
            const p1 = imgToCanvas(b.x1, b.y1);
            const p2 = imgToCanvas(b.x2, b.y2);
            const col = colorFor(b.className);
            ctx.strokeStyle = col;
            ctx.lineWidth = 2.5;
            ctx.strokeRect(p1.x, p1.y, p2.x - p1.x, p2.y - p1.y);

            // Label bg
            const label = `${b.className}`;
            ctx.font = "bold 13px Inter, sans-serif";
            const tw = ctx.measureText(label).width;
            ctx.fillStyle = col;
            ctx.fillRect(p1.x, p1.y - 20, tw + 10, 20);
            ctx.fillStyle = "#fff";
            ctx.fillText(label, p1.x + 5, p1.y - 6);
        });

        // Drawing preview
        if (drawing) {
            ctx.setLineDash([6, 4]);
            ctx.strokeStyle = "#fff";
            ctx.lineWidth = 1.5;
            ctx.strokeRect(startX, startY, tempX - startX, tempY - startY);
            ctx.setLineDash([]);
        }
    }

    // ── Resize canvas to fit wrapper ──────────────────────────
    function resizeCanvas() {
        const rect = canvasWrapper.getBoundingClientRect();
        canvas.width  = rect.width;
        canvas.height = Math.max(rect.height, 480);
        fitImage();
    }

    function fitImage() {
        if (!curImg) return;
        scale = Math.min(canvas.width / curImg.width, canvas.height / curImg.height, 1);
        offX = (canvas.width  - curImg.width  * scale) / 2;
        offY = (canvas.height - curImg.height * scale) / 2;
        redraw();
    }

    window.addEventListener("resize", () => { resizeCanvas(); });

    // ── Mouse events (draw bounding box) ──────────────────────
    canvas.addEventListener("mousedown", e => {
        if (!curImg) return;
        const active = activeClassSel.value;
        if (!active) { toast("Select a class first!", "error"); return; }
        const pos = mouseToCanvas(e);
        drawing = true;
        startX = pos.x; startY = pos.y;
        tempX  = pos.x; tempY  = pos.y;
    });

    canvas.addEventListener("mousemove", e => {
        if (!drawing) return;
        const pos = mouseToCanvas(e);
        tempX = pos.x; tempY = pos.y;
        redraw();
    });

    canvas.addEventListener("mouseup", e => {
        if (!drawing) return;
        drawing = false;
        const pos = mouseToCanvas(e);

        // Convert to image coords
        const p1 = canvasToImg(Math.min(startX, pos.x), Math.min(startY, pos.y));
        const p2 = canvasToImg(Math.max(startX, pos.x), Math.max(startY, pos.y));

        // Clamp to image bounds
        const x1 = Math.max(0, Math.min(p1.x, curImg.width));
        const y1 = Math.max(0, Math.min(p1.y, curImg.height));
        const x2 = Math.max(0, Math.min(p2.x, curImg.width));
        const y2 = Math.max(0, Math.min(p2.y, curImg.height));

        // Minimum size check (at least 5px)
        if (Math.abs(x2 - x1) < 5 || Math.abs(y2 - y1) < 5) {
            redraw();
            return;
        }

        boxes.push({ x1, y1, x2, y2, className: activeClassSel.value });
        renderBoxList();
        redraw();
    });

    canvas.addEventListener("mouseleave", () => {
        if (drawing) { drawing = false; redraw(); }
    });

    // ── Box list in sidebar ───────────────────────────────────
    function renderBoxList() {
        boxCount.textContent = boxes.length;
        saveBtn.disabled = (boxes.length === 0 && images.length === 0);
        boxList.innerHTML = "";
        boxes.forEach((b, i) => {
            const el = document.createElement("div");
            el.className = "box-item";
            el.innerHTML = `
                <span class="box-label">
                    <span class="box-color" style="background:${colorFor(b.className)}"></span>
                    ${b.className} — (${Math.round(b.x1)},${Math.round(b.y1)}) → (${Math.round(b.x2)},${Math.round(b.y2)})
                </span>
                <span class="box-del" data-idx="${i}">✕</span>`;
            boxList.appendChild(el);
        });

        boxList.querySelectorAll(".box-del").forEach(btn => {
            btn.addEventListener("click", () => {
                boxes.splice(parseInt(btn.dataset.idx), 1);
                renderBoxList();
                redraw();
            });
        });
    }

    // ── Upload ────────────────────────────────────────────────
    fileInput.addEventListener("change", async () => {
        const files = fileInput.files;
        if (!files.length) return;
        const fd = new FormData();
        for (const f of files) fd.append("files", f);

        try {
            const res = await fetch("/upload", { method: "POST", body: fd });
            const data = await res.json();
            if (data.error) throw new Error(data.error);
            toast(`Uploaded ${data.count} image(s)`, "success");
            await loadImageList();
            if (currentIdx < 0 && images.length) loadImageAt(0);
        } catch (err) {
            toast(err.message, "error");
        }
        fileInput.value = "";
    });

    // ── Image navigation ──────────────────────────────────────
    async function loadImageList() {
        const res = await fetch("/images");
        const data = await res.json();
        images = data.images;
        updateNav();
    }

    function updateNav() {
        imageCounter.textContent = images.length ? `${currentIdx + 1} / ${images.length}` : "0 / 0";
        prevBtn.disabled = currentIdx <= 0;
        nextBtn.disabled = currentIdx >= images.length - 1;
        placeholder.classList.toggle("hidden", images.length > 0);
    }

    function loadImageAt(idx) {
        if (idx < 0 || idx >= images.length) return;
        currentIdx = idx;
        const filename = images[idx];
        imageInfo.textContent = filename;

        const img = new Image();
        img.onload = async () => {
            curImg = img;
            resizeCanvas();

            // Load existing annotations
            try {
                const res = await fetch(`/annotations/${filename}`);
                const data = await res.json();
                boxes = data.boxes.map(b => ({
                    x1: (b.x_center - b.width / 2) * img.width,
                    y1: (b.y_center - b.height / 2) * img.height,
                    x2: (b.x_center + b.width / 2) * img.width,
                    y2: (b.y_center + b.height / 2) * img.height,
                    className: b.class_name,
                }));
            } catch { boxes = []; }

            renderBoxList();
            redraw();
            updateNav();
            saveBtn.disabled = false;
        };
        img.onerror = () => toast(`Failed to load ${filename}`, "error");
        img.src = `/image/${filename}`;
    }

    prevBtn.addEventListener("click", () => { if (currentIdx > 0) loadImageAt(currentIdx - 1); });
    nextBtn.addEventListener("click", () => { if (currentIdx < images.length - 1) loadImageAt(currentIdx + 1); });

    // ── Save annotation ───────────────────────────────────────
    saveBtn.addEventListener("click", async () => {
        if (currentIdx < 0) return;
        const filename = images[currentIdx];
        const yoloBoxes = boxes.map(b => ({
            class_name: b.className,
            x_center: ((b.x1 + b.x2) / 2) / curImg.width,
            y_center: ((b.y1 + b.y2) / 2) / curImg.height,
            width:    Math.abs(b.x2 - b.x1) / curImg.width,
            height:   Math.abs(b.y2 - b.y1) / curImg.height,
        }));

        try {
            const res = await fetch("/save_annotation", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ filename, boxes: yoloBoxes }),
            });
            const data = await res.json();
            if (data.error) throw new Error(data.error);
            toast(`Saved ${data.box_count} box(es) for ${filename}`, "success");
            // Reload classes in case new ones were added
            await loadClasses();
        } catch (err) {
            toast(err.message, "error");
        }
    });

    // ── Class management ──────────────────────────────────────
    async function loadClasses() {
        const res = await fetch("/classes");
        const data = await res.json();
        classes = data.classes;
        renderClasses();
    }

    function renderClasses() {
        // Tags
        classList.innerHTML = "";
        classes.forEach((c, i) => {
            const tag = document.createElement("span");
            tag.className = "class-tag";
            tag.style.background = COLORS[i % COLORS.length];
            tag.innerHTML = `${c} <span class="del" data-name="${c}">✕</span>`;
            classList.appendChild(tag);
        });
        classList.querySelectorAll(".del").forEach(btn => {
            btn.addEventListener("click", async () => {
                await fetch("/delete_class", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ name: btn.dataset.name }),
                });
                await loadClasses();
            });
        });

        // Dropdown
        const prev = activeClassSel.value;
        activeClassSel.innerHTML = '<option value="">-- select --</option>';
        classes.forEach(c => {
            const opt = document.createElement("option");
            opt.value = c; opt.textContent = c;
            activeClassSel.appendChild(opt);
        });
        if (classes.includes(prev)) activeClassSel.value = prev;
        else if (classes.length) activeClassSel.value = classes[0];
    }

    addClassBtn.addEventListener("click", async () => {
        const name = classInput.value.trim();
        if (!name) return;
        await fetch("/add_class", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name }),
        });
        classInput.value = "";
        await loadClasses();
        toast(`Class "${name}" added`, "success");
    });
    classInput.addEventListener("keydown", e => { if (e.key === "Enter") addClassBtn.click(); });

    // ── Stats ─────────────────────────────────────────────────
    async function fetchStats() {
        const res = await fetch("/stats");
        const s = await res.json();
        statsArea.innerHTML = `
            <b>Train:</b> ${s.train_images} imgs, ${s.train_labels} labels<br>
            <b>Val:</b> ${s.val_images} imgs, ${s.val_labels} labels<br>
            <b>Classes:</b> ${s.classes.length ? s.classes.join(", ") : "—"}<br>
            <b>data.yaml:</b> ${s.yaml_ready ? "✅ Ready" : "❌ Not yet"}<br>
            <b>best.pt:</b> ${s.model_ready ? "✅ Trained" : "⏳ Not yet"}`;
    }
    refreshStats.addEventListener("click", fetchStats);

    // ── Prepare dataset ───────────────────────────────────────
    prepareBtn.addEventListener("click", async () => {
        prepareBtn.disabled = true;
        try {
            const res = await fetch("/prepare_dataset", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ split: 0.8 }),
            });
            const data = await res.json();
            if (data.error) throw new Error(data.error);
            toast(`Dataset prepared! Train: ${data.train_count}, Val: ${data.val_count}`, "success");
            await fetchStats();
            // Reload image list (val images moved out)
            await loadImageList();
            if (images.length && currentIdx >= images.length) loadImageAt(images.length - 1);
            else if (images.length) { updateNav(); redraw(); }
        } catch (err) {
            toast(err.message, "error");
        }
        prepareBtn.disabled = false;
    });

    // ── Training ──────────────────────────────────────────────
    trainBtn.addEventListener("click", async () => {
        trainBtn.disabled = true;
        trainLog.classList.remove("hidden");
        trainLog.textContent = "Starting training…\n";
        trainStatus.textContent = "";
        trainStatus.className = "status-msg";

        try {
            const res = await fetch("/start_training", { method: "POST" });
            const data = await res.json();
            if (data.error) throw new Error(data.error);
            toast("Training started!", "info");
            // Start polling
            trainPollId = setInterval(pollTraining, 2000);
        } catch (err) {
            toast(err.message, "error");
            trainBtn.disabled = false;
        }
    });

    async function pollTraining() {
        try {
            const res = await fetch("/training_status");
            const s = await res.json();
            trainLog.textContent = s.log.join("\n");
            trainLog.scrollTop = trainLog.scrollHeight;

            if (s.finished || !s.running) {
                clearInterval(trainPollId);
                trainBtn.disabled = false;
                if (s.error) {
                    trainStatus.textContent = `❌ ${s.error}`;
                    trainStatus.className = "status-msg err";
                    toast("Training failed!", "error");
                } else {
                    trainStatus.textContent = "✅ Training complete! best.pt saved.";
                    trainStatus.className = "status-msg ok";
                    toast("Training complete! best.pt saved.", "success");
                }
                await fetchStats();
            }
        } catch { /* ignore polling errors */ }
    }

    // ── Init ──────────────────────────────────────────────────
    (async () => {
        await loadClasses();
        await loadImageList();
        if (images.length) loadImageAt(0);
        resizeCanvas();
        await fetchStats();
    })();
})();
