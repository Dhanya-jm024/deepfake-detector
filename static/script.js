// ============================================
// DEEPFAKE DETECTOR — Frontend Logic
// ============================================

(function () {
    "use strict";

    // ---------- DOM ELEMENTS ----------
    const uploadZone = document.getElementById("upload-zone");
    const fileInput = document.getElementById("file-input");
    const filePreview = document.getElementById("file-preview");
    const previewImage = document.getElementById("preview-image");
    const previewVideo = document.getElementById("preview-video");
    const previewPlaceholder = document.getElementById("preview-placeholder");
    const previewName = document.getElementById("preview-name");
    const previewSize = document.getElementById("preview-size");
    const btnAnalyze = document.getElementById("btn-analyze");
    const btnCancel = document.getElementById("btn-cancel");
    const btnNew = document.getElementById("btn-new");
    const btnClearHistory = document.getElementById("btn-clear-history");
    const urlInput = document.getElementById("url-input");
    const btnFetchAnalyze = document.getElementById("btn-fetch-analyze");

    const uploadSection = document.getElementById("upload-section");
    const scanningSection = document.getElementById("scanning-section");
    const resultsSection = document.getElementById("results-section");
    const chartSection = document.getElementById("chart-section");

    const verdictBadge = document.getElementById("verdict-badge");
    const verdictText = document.getElementById("verdict-text");
    const gaugeFill = document.getElementById("gauge-fill");
    const gaugePct = document.getElementById("gauge-pct");
    const statFrames = document.getElementById("stat-frames");
    const statFaces = document.getElementById("stat-faces");
    const statFakep = document.getElementById("stat-fakep");
    const statModel = document.getElementById("stat-model");
    const frameChart = document.getElementById("frame-chart");
    const historyList = document.getElementById("history-list");
    const toastContainer = document.getElementById("toast-container");

    let selectedFile = null;
    let currentScanResult = null;
    const MAX_FILE_SIZE = 100 * 1024 * 1024; // 100MB
    const HISTORY_KEY = "deepfake_history";
    const MAX_HISTORY = 10;

    // ---------- NEW DOM ELEMENTS FOR GEMINI ----------
    const btnGeminiReport = document.getElementById("btn-gemini-report");
    const btnGeminiSource = document.getElementById("btn-gemini-source");
    const geminiReportBox = document.getElementById("gemini-report-box");
    const geminiReportContent = document.getElementById("gemini-report-content");

    const jarvisChatBtn = document.getElementById("jarvis-chat-btn");
    const jarvisChatWindow = document.getElementById("jarvis-chat-window");
    const btnCloseChat = document.getElementById("btn-close-chat");
    const chatMessages = document.getElementById("chat-messages");
    const chatInput = document.getElementById("chat-input");
    const btnSendChat = document.getElementById("btn-send-chat");
    const chatBadge = document.getElementById("chat-badge");

    // ---------- TOAST NOTIFICATIONS ----------
    function showToast(message, type) {
        type = type || "error";
        var toast = document.createElement("div");
        toast.className = "toast " + type;
        toast.textContent = message;
        toastContainer.appendChild(toast);

        setTimeout(function () {
            toast.classList.add("removing");
            setTimeout(function () {
                if (toast.parentNode) toast.parentNode.removeChild(toast);
            }, 300);
        }, 4000);
    }

    // ---------- FILE HELPERS ----------
    function formatSize(bytes) {
        if (bytes < 1024) return bytes + " B";
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
        return (bytes / (1024 * 1024)).toFixed(1) + " MB";
    }

    function isValidFile(file) {
        var validTypes = [
            "video/mp4", "video/avi", "video/quicktime", "video/x-msvideo",
            "video/webm", "video/x-matroska",
            "image/jpeg", "image/png", "image/webp", "image/bmp"
        ];
        var ext = file.name.split(".").pop().toLowerCase();
        var validExts = ["mp4", "avi", "mov", "mkv", "webm", "flv", "wmv",
                         "jpg", "jpeg", "png", "webp", "bmp", "tiff"];

        return validTypes.indexOf(file.type) !== -1 || validExts.indexOf(ext) !== -1;
    }

    function isVideo(file) {
        var ext = file.name.split(".").pop().toLowerCase();
        return ["mp4", "avi", "mov", "mkv", "webm", "flv", "wmv"].indexOf(ext) !== -1
               || file.type.startsWith("video/");
    }

    // ---------- FILE SELECTION ----------
    function handleFile(file) {
        if (!file) return;

        if (!isValidFile(file)) {
            showToast("Unsupported file format. Use video or image files.", "error");
            return;
        }

        if (file.size > MAX_FILE_SIZE) {
            showToast("File too large. Maximum size is 100MB.", "error");
            return;
        }

        selectedFile = file;
        showPreview(file);
    }

    previewVideo.addEventListener("error", function () {
        previewVideo.classList.add("hidden");
        previewPlaceholder.classList.remove("hidden");
    });

    function showPreview(file) {
        uploadZone.classList.add("hidden");
        filePreview.classList.remove("hidden");

        previewName.textContent = file.name;
        previewSize.textContent = formatSize(file.size);

        // Show media preview
        previewImage.classList.add("hidden");
        previewVideo.classList.add("hidden");
        previewPlaceholder.classList.add("hidden");

        var url = URL.createObjectURL(file);

        if (isVideo(file)) {
            previewVideo.src = url;
            previewVideo.classList.remove("hidden");
        } else {
            previewImage.src = url;
            previewImage.classList.remove("hidden");
        }
    }

    function resetToUpload() {
        selectedFile = null;
        fileInput.value = "";
        uploadZone.classList.remove("hidden");
        filePreview.classList.add("hidden");
        scanningSection.classList.add("hidden");
        resultsSection.classList.add("hidden");

        previewImage.classList.add("hidden");
        previewVideo.classList.add("hidden");
        previewPlaceholder.classList.add("hidden");
        previewImage.src = "";
        previewVideo.src = "";
        urlInput.value = "";
        currentScanResult = null;

        // Show upload section
        uploadSection.classList.remove("hidden");
    }

    // ---------- DRAG & DROP ----------
    uploadZone.addEventListener("click", function () {
        fileInput.click();
    });

    fileInput.addEventListener("change", function () {
        if (fileInput.files.length > 0) {
            handleFile(fileInput.files[0]);
        }
    });

    uploadZone.addEventListener("dragover", function (e) {
        e.preventDefault();
        uploadZone.classList.add("drag-over");
    });

    uploadZone.addEventListener("dragleave", function (e) {
        e.preventDefault();
        uploadZone.classList.remove("drag-over");
    });

    uploadZone.addEventListener("drop", function (e) {
        e.preventDefault();
        uploadZone.classList.remove("drag-over");
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // Prevent default drag behavior on body
    document.body.addEventListener("dragover", function (e) { e.preventDefault(); });
    document.body.addEventListener("drop", function (e) { e.preventDefault(); });

    // ---------- ANALYZE ----------
    btnAnalyze.addEventListener("click", function () {
        if (!selectedFile) return;
        runAnalysis(selectedFile);
    });

    btnCancel.addEventListener("click", resetToUpload);
    btnNew.addEventListener("click", resetToUpload);

    btnFetchAnalyze.addEventListener("click", function () {
        var url = urlInput.value.trim();
        if (!url) {
            showToast("Please enter a valid URL.", "error");
            return;
        }
        runUrlAnalysis(url);
    });

    urlInput.addEventListener("keydown", function (e) {
        if (e.key === "Enter") {
            var url = urlInput.value.trim();
            if (!url) {
                showToast("Please enter a valid URL.", "error");
                return;
            }
            runUrlAnalysis(url);
        }
    });

    function runUrlAnalysis(url) {
        // Show scanning
        uploadSection.classList.add("hidden");
        resultsSection.classList.add("hidden");
        scanningSection.classList.remove("hidden");

        var formData = new FormData();
        formData.append("url", url);

        fetch("/predict", {
            method: "POST",
            body: formData,
        })
        .then(function (res) {
            if (!res.ok) {
                return res.json().then(function (data) {
                    throw new Error(data.error || "Server error " + res.status);
                });
            }
            return res.json();
        })
        .then(function (data) {
            if (data.error) {
                showToast(data.error, "error");
                resetToUpload();
                return;
            }

            // Extract label name from URL for display
            var filename = "URL: " + url.split("/").pop().split("?")[0] || url;
            if (filename.length > 40) filename = filename.substring(0, 37) + "...";

            showResults(data, filename);
            saveToHistory(data, filename);
        })
        .catch(function (err) {
            showToast("Analysis failed: " + err.message, "error");
            resetToUpload();
        });
    }

    function runAnalysis(file) {
        // Show scanning
        uploadSection.classList.add("hidden");
        resultsSection.classList.add("hidden");
        scanningSection.classList.remove("hidden");

        var formData = new FormData();
        var fieldName = isVideo(file) ? "video" : "image";
        formData.append(fieldName, file);

        fetch("/predict", {
            method: "POST",
            body: formData,
        })
        .then(function (res) {
            if (!res.ok) {
                return res.json().then(function (data) {
                    throw new Error(data.error || "Server error " + res.status);
                });
            }
            return res.json();
        })
        .then(function (data) {
            if (data.error) {
                showToast(data.error, "error");
                resetToUpload();
                return;
            }

            showResults(data, file.name);
            saveToHistory(data, file.name);
        })
        .catch(function (err) {
            showToast("Analysis failed: " + err.message, "error");
            resetToUpload();
        });
    }

    // ---------- SHOW RESULTS ----------
    function showResults(data, filename) {
        currentScanResult = data;
        geminiReportBox.classList.add("hidden");
        btnGeminiReport.classList.remove("hidden");
        btnGeminiReport.removeAttribute("disabled");
        btnGeminiReport.innerHTML = `
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" width="16" height="16">
                <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"></path>
                <polyline points="3.27 6.96 12 12.01 20.73 6.96"></polyline>
                <line x1="12" y1="22.08" x2="12" y2="12"></line>
            </svg>
            Generate Gemini AI Forensic Report
        `;

        if (data.keyframe_path) {
            btnGeminiSource.classList.remove("hidden");
            btnGeminiSource.removeAttribute("disabled");
            btnGeminiSource.innerHTML = `
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" width="16" height="16">
                    <circle cx="12" cy="12" r="10"></circle>
                    <line x1="2" y1="12" x2="22" y2="12"></line>
                    <path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"></path>
                </svg>
                Find Original Source Video
            `;
        } else {
            btnGeminiSource.classList.add("hidden");
        }

        scanningSection.classList.add("hidden");
        resultsSection.classList.remove("hidden");

        var isFake = data.result === "FAKE";
        var confidence = data.confidence || 0;

        // Verdict
        verdictText.textContent = data.result;
        verdictBadge.setAttribute("class", "verdict-badge " + (isFake ? "fake" : "real"));

        // Gauge animation
        var circumference = 2 * Math.PI * 52; // r=52
        var offset = circumference - (confidence / 100) * circumference;
        gaugeFill.setAttribute("class", "gauge-fill " + (isFake ? "fake" : "real"));
        // Reset then animate
        gaugeFill.style.strokeDashoffset = circumference;
        requestAnimationFrame(function () {
            requestAnimationFrame(function () {
                gaugeFill.style.strokeDashoffset = offset;
            });
        });

        // Animate number
        animateNumber(gaugePct, 0, confidence, 1200);

        // Stats
        statFrames.textContent = data.frames_analyzed || "1";
        statFaces.textContent = data.faces_detected !== undefined ? data.faces_detected : "—";
        statFakep.textContent = (data.fake_probability !== undefined ? data.fake_probability + "%" : "—");
        statModel.textContent = data.model || "—";

        // Frame chart
        if (data.frame_results && data.frame_results.length > 1) {
            chartSection.classList.remove("hidden");
            renderChart(data.frame_results);
        } else {
            chartSection.classList.add("hidden");
        }
    }

    function animateNumber(el, start, end, duration) {
        var startTime = null;
        function step(timestamp) {
            if (!startTime) startTime = timestamp;
            var progress = Math.min((timestamp - startTime) / duration, 1);
            var eased = 1 - Math.pow(1 - progress, 3); // ease-out cubic
            var current = Math.round(start + (end - start) * eased * 100) / 100;
            el.textContent = current.toFixed(1);
            if (progress < 1) {
                requestAnimationFrame(step);
            } else {
                el.textContent = end.toFixed(1);
            }
        }
        requestAnimationFrame(step);
    }

    // ---------- FRAME CHART ----------
    function renderChart(frameResults) {
        frameChart.innerHTML = "";

        for (var i = 0; i < frameResults.length; i++) {
            var val = frameResults[i];
            var bar = document.createElement("div");
            bar.className = "chart-bar " + (val > 0.5 ? "bar-fake" : "bar-real");
            bar.setAttribute("data-value", (val * 100).toFixed(1) + "%");
            bar.style.height = "0%";
            frameChart.appendChild(bar);

            // Animate bars with stagger
            (function (barEl, value, index) {
                setTimeout(function () {
                    barEl.style.height = Math.max(4, value * 100) + "%";
                }, 100 + index * 30);
            })(bar, val, i);
        }
    }

    // ---------- HISTORY ----------
    function getHistory() {
        try {
            var data = localStorage.getItem(HISTORY_KEY);
            return data ? JSON.parse(data) : [];
        } catch (e) {
            return [];
        }
    }

    function saveToHistory(data, filename) {
        var history = getHistory();
        history.unshift({
            filename: filename,
            result: data.result,
            confidence: data.confidence,
            frames: data.frames_analyzed,
            timestamp: new Date().toISOString(),
        });

        if (history.length > MAX_HISTORY) {
            history = history.slice(0, MAX_HISTORY);
        }

        localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
        renderHistory();
    }

    function renderHistory() {
        var history = getHistory();

        if (history.length === 0) {
            historyList.innerHTML = '<p class="history-empty">No analyses yet</p>';
            return;
        }

        historyList.innerHTML = "";

        for (var i = 0; i < history.length; i++) {
            var item = history[i];
            var div = document.createElement("div");
            div.className = "history-item";

            var isFake = item.result === "FAKE";
            var time = formatTimeAgo(item.timestamp);

            div.innerHTML =
                '<span class="history-badge ' + (isFake ? "fake" : "real") + '">' + item.result + '</span>' +
                '<div class="history-details">' +
                    '<p class="history-name">' + escapeHtml(item.filename) + '</p>' +
                    '<p class="history-meta">' + item.confidence + '% confidence • ' + time + '</p>' +
                '</div>';

            historyList.appendChild(div);
        }
    }

    function escapeHtml(text) {
        var div = document.createElement("div");
        div.textContent = text;
        return div.innerHTML;
    }

    function formatTimeAgo(isoString) {
        var now = new Date();
        var then = new Date(isoString);
        var diff = Math.floor((now - then) / 1000);

        if (diff < 60) return "just now";
        if (diff < 3600) return Math.floor(diff / 60) + "m ago";
        if (diff < 86400) return Math.floor(diff / 3600) + "h ago";
        return Math.floor(diff / 86400) + "d ago";
    }

    btnClearHistory.addEventListener("click", function () {
        localStorage.removeItem(HISTORY_KEY);
        renderHistory();
        showToast("History cleared", "success");
    });

    // ---------- GEMINI AI REPORT ----------
    btnGeminiReport.addEventListener("click", function () {
        if (!currentScanResult) return;
        
        btnGeminiReport.setAttribute("disabled", "true");
        btnGeminiReport.innerHTML = `<span class="sparkle-icon">✨</span> Generating report...`;

        fetch("/ai-report", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                result: currentScanResult.result,
                confidence: currentScanResult.confidence,
                model: currentScanResult.model,
                frames_analyzed: currentScanResult.frames_analyzed,
                faces_detected: currentScanResult.faces_detected,
            }),
        })
        .then(function (res) {
            if (!res.ok) throw new Error("Server error");
            return res.json();
        })
        .then(function (data) {
            if (data.error) throw new Error(data.error);
            
            geminiReportBox.classList.remove("hidden");
            btnGeminiReport.classList.add("hidden");
            
            // Render markdown-like bold highlights into HTML
            var formattedText = data.report
                .replace(/\n\n/g, "</p><p>")
                .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
            geminiReportContent.innerHTML = "<p>" + formattedText + "</p>";
        })
        .catch(function (err) {
            showToast("Failed to generate AI report: " + err.message, "error");
            btnGeminiReport.removeAttribute("disabled");
            btnGeminiReport.innerHTML = `
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" width="16" height="16">
                    <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"></path>
                    <polyline points="3.27 6.96 12 12.01 20.73 6.96"></polyline>
                    <line x1="12" y1="22.08" x2="12" y2="12"></line>
                </svg>
                Generate Gemini AI Forensic Report
            `;
        });
    });

    // ---------- GEMINI AI ORIGINAL SOURCE FINDER ----------
    btnGeminiSource.addEventListener("click", function () {
        if (!currentScanResult || !currentScanResult.keyframe_path) return;
        
        btnGeminiSource.setAttribute("disabled", "true");
        btnGeminiSource.innerHTML = `<span class="sparkle-icon">🔍</span> Searching Web...`;

        fetch("/find-source", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                keyframe_path: currentScanResult.keyframe_path,
            }),
        })
        .then(function (res) {
            if (!res.ok) throw new Error("Server error or expired keyframe");
            return res.json();
        })
        .then(function (data) {
            if (data.error) throw new Error(data.error);
            
            geminiReportBox.classList.remove("hidden");
            btnGeminiSource.classList.add("hidden");
            btnGeminiReport.classList.add("hidden");
            
            // Format bold text and clean links
            var formattedText = data.source_info
                .replace(/\n\n/g, "</p><p>")
                .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
                .replace(/\[(.*?)\]\((.*?)\)/g, '<a href="$2" target="_blank" style="color: var(--accent); text-decoration: underline; font-weight: 500;">$1</a>');
                
            geminiReportContent.innerHTML = "<p>" + formattedText + "</p>";
        })
        .catch(function (err) {
            showToast("Failed to find original source: " + err.message, "error");
            btnGeminiSource.removeAttribute("disabled");
            btnGeminiSource.innerHTML = `
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" width="16" height="16">
                    <circle cx="12" cy="12" r="10"></circle>
                    <line x1="2" y1="12" x2="22" y2="12"></line>
                    <path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"></path>
                </svg>
                Find Original Source Video
            `;
        });
    });

    // ---------- JARVIS AI ASSISTANT CHAT ----------
    jarvisChatBtn.addEventListener("click", function () {
        jarvisChatWindow.classList.toggle("hidden");
        chatBadge.classList.add("hidden");
        if (!jarvisChatWindow.classList.contains("hidden")) {
            chatInput.focus();
        }
    });

    btnCloseChat.addEventListener("click", function () {
        jarvisChatWindow.classList.add("hidden");
    });

    btnSendChat.addEventListener("click", sendChatMessage);
    chatInput.addEventListener("keydown", function (e) {
        if (e.key === "Enter") {
            sendChatMessage();
        }
    });

    function sendChatMessage() {
        var text = chatInput.value.trim();
        if (!text) return;

        // Render user message
        appendChatMessage(text, "user");
        chatInput.value = "";

        // Show typing indicator
        var typingDiv = document.createElement("div");
        typingDiv.className = "chat-message assistant typing";
        typingDiv.innerHTML = `
            <div class="typing-bubble">
                <span class="typing-dot"></span>
                <span class="typing-dot"></span>
                <span class="typing-dot"></span>
            </div>
        `;
        chatMessages.appendChild(typingDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;

        fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({ message: text }),
        })
        .then(function (res) {
            if (!res.ok) throw new Error("Server error");
            return res.json();
        })
        .then(function (data) {
            // Remove typing indicator
            if (typingDiv.parentNode) typingDiv.parentNode.removeChild(typingDiv);

            if (data.error) throw new Error(data.error);

            appendChatMessage(data.response, "assistant");
        })
        .catch(function (err) {
            if (typingDiv.parentNode) typingDiv.parentNode.removeChild(typingDiv);
            appendChatMessage("Forgive me, my connection to the matrix was interrupted. Please try again.", "assistant");
        });
    }

    function appendChatMessage(text, sender) {
        var div = document.createElement("div");
        div.className = "chat-message " + sender;
        div.textContent = text;
        chatMessages.appendChild(div);
        chatMessages.scrollTop = chatMessages.scrollHeight;

        // If chat window is hidden, increment badge
        if (sender === "assistant" && jarvisChatWindow.classList.contains("hidden")) {
            chatBadge.textContent = "1";
            chatBadge.classList.remove("hidden");
        }
    }

    // ---------- INIT ----------
    renderHistory();

})();
