/**
 * YOLOv5 Object Detection — Frontend Logic
 */
(() => {
    "use strict";

    // ── DOM refs ──────────────────────────────────────────────
    const imageInput     = document.getElementById("imageInput");
    const videoInput     = document.getElementById("videoInput");
    const imageUploadBtn = document.getElementById("imageUploadBtn");
    const videoUploadBtn = document.getElementById("videoUploadBtn");

    // Image: single Detect button
    const imageActions   = document.getElementById("imageActions");
    const detectBtn      = document.getElementById("detectBtn");

    // Video: Start + Stop buttons
    const videoActions   = document.getElementById("videoActions");
    const startBtn       = document.getElementById("startBtn");
    const stopBtn        = document.getElementById("stopBtn");

    const statusText     = document.getElementById("statusText");
    const placeholder    = document.getElementById("placeholder");
    const displayImage   = document.getElementById("displayImage");
    const displayVideo   = document.getElementById("displayVideo");
    const streamImage    = document.getElementById("streamImage");
    const loadingOverlay = document.getElementById("loadingOverlay");
    const toastContainer = document.getElementById("toastContainer");

    // ── State ─────────────────────────────────────────────────
    let uploadedFile = { filename: null, type: null };

    // ── Helpers ───────────────────────────────────────────────
    function showToast(message, type = "info") {
        const toast = document.createElement("div");
        toast.className = `toast ${type}`;
        toast.textContent = message;
        toastContainer.appendChild(toast);
        setTimeout(() => {
            toast.classList.add("fade-out");
            toast.addEventListener("animationend", () => toast.remove());
        }, 3500);
    }

    function setStatus(text, cls = "") {
        statusText.textContent = text;
        statusText.className = "status-text" + (cls ? ` ${cls}` : "");
    }

    function hideAll() {
        placeholder.classList.add("hidden");
        displayImage.classList.add("hidden");
        displayVideo.classList.add("hidden");
        streamImage.classList.add("hidden");
    }

    function showLoading(show) {
        loadingOverlay.classList.toggle("hidden", !show);
    }

    /** Show only the correct action buttons based on upload type */
    function showActionsFor(type) {
        if (type === "image") {
            imageActions.classList.remove("hidden");
            videoActions.classList.add("hidden");
        } else {
            videoActions.classList.remove("hidden");
            imageActions.classList.add("hidden");
            startBtn.disabled = false;
            stopBtn.disabled  = true;
        }
    }

    // ── Upload handlers ───────────────────────────────────────
    imageInput.addEventListener("change", () => uploadFile("image"));
    videoInput.addEventListener("change", () => uploadFile("video"));

    async function uploadFile(type) {
        const input = type === "image" ? imageInput : videoInput;
        const file  = input.files[0];
        if (!file) return;

        const formData = new FormData();
        formData.append("file", file);

        const endpoint = type === "image" ? "/upload_image" : "/upload_video";

        setStatus("Uploading…");
        showLoading(true);

        try {
            const res  = await fetch(endpoint, { method: "POST", body: formData });
            const data = await res.json();

            if (!res.ok || data.error) throw new Error(data.error || "Upload failed");

            uploadedFile.filename = data.filename;
            uploadedFile.type     = data.type;

            // Show preview
            hideAll();
            if (type === "image") {
                displayImage.src = data.url;
                displayImage.classList.remove("hidden");
                imageUploadBtn.classList.add("active");
                videoUploadBtn.classList.remove("active");
            } else {
                displayVideo.src = data.url;
                displayVideo.classList.remove("hidden");
                videoUploadBtn.classList.add("active");
                imageUploadBtn.classList.remove("active");
            }

            // Show context-appropriate buttons
            showActionsFor(type);

            setStatus(`✓ ${data.filename} uploaded`, "success");
            showToast(`${type === "image" ? "Image" : "Video"} uploaded!`, "success");
        } catch (err) {
            setStatus(`✗ ${err.message}`, "error");
            showToast(err.message, "error");
        } finally {
            showLoading(false);
            input.value = "";
        }
    }

    // ── Image: Detect button ──────────────────────────────────
    detectBtn.addEventListener("click", async () => {
        if (!uploadedFile.filename) {
            showToast("Please upload an image first!", "error");
            return;
        }

        showLoading(true);
        setStatus("Running detection…");
        detectBtn.disabled = true;

        try {
            await fetch("/start_detection", { method: "POST" });

            const detUrl = `/detect_image/${encodeURIComponent(uploadedFile.filename)}?t=${Date.now()}`;
            hideAll();
            displayImage.src = detUrl;
            displayImage.classList.remove("hidden");

            displayImage.onload = () => {
                showLoading(false);
                detectBtn.disabled = false;
                setStatus("Detection complete — bounding boxes shown (≥80% confidence)", "detecting");
                showToast("Detection complete!", "success");
            };
            displayImage.onerror = () => {
                showLoading(false);
                detectBtn.disabled = false;
                setStatus("Error processing image", "error");
                showToast("Error processing image", "error");
            };
        } catch (err) {
            showLoading(false);
            detectBtn.disabled = false;
            setStatus(`✗ ${err.message}`, "error");
            showToast(err.message, "error");
        }
    });

    // ── Video: Start Detection ────────────────────────────────
    startBtn.addEventListener("click", async () => {
        if (!uploadedFile.filename) {
            showToast("Please upload a video first!", "error");
            return;
        }

        showLoading(true);
        setStatus("Starting detection…");

        try {
            const res  = await fetch("/start_detection", { method: "POST" });
            const data = await res.json();
            if (!data.success) throw new Error("Failed to start detection");

            startBtn.disabled = true;
            stopBtn.disabled  = false;

            // Switch to MJPEG stream
            hideAll();
            const streamUrl = `/video_feed/${encodeURIComponent(uploadedFile.filename)}?t=${Date.now()}`;
            streamImage.src = streamUrl;
            streamImage.classList.remove("hidden");

            streamImage.onload = () => {
                showLoading(false);
                setStatus("Streaming — detection active (≥80% confidence)", "detecting");
            };
            setTimeout(() => showLoading(false), 3000); // fallback

            showToast("Video detection started!", "info");
        } catch (err) {
            showLoading(false);
            setStatus(`✗ ${err.message}`, "error");
            showToast(err.message, "error");
        }
    });

    // ── Video: Stop Detection ─────────────────────────────────
    stopBtn.addEventListener("click", async () => {
        try {
            await fetch("/stop_detection", { method: "POST" });
        } catch (_) { /* ignore */ }

        startBtn.disabled = false;
        stopBtn.disabled  = true;

        // Kill MJPEG stream, show original video
        streamImage.src = "";
        streamImage.classList.add("hidden");
        displayVideo.classList.remove("hidden");

        setStatus("Detection stopped", "");
        showToast("Detection stopped", "info");
    });
})();
