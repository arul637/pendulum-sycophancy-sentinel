const imageInput = document.getElementById("imageInput");
const uploadArea = document.getElementById("uploadArea");
const uploadPlaceholder = document.getElementById("uploadPlaceholder");
const previewImg = document.getElementById("previewImg");
const questionInput = document.getElementById("questionInput");
const sendBtn = document.getElementById("sendBtn");
const chatForm = document.getElementById("chatForm");
const chatMessages = document.getElementById("chatMessages");
const resetBtn = document.getElementById("resetBtn");
const anchorBox = document.getElementById("anchorBox");
const anchorText = document.getElementById("anchorText");
const chatStatus = document.getElementById("chatStatus");

let imageUploaded = false;
let busy = false;

uploadArea.addEventListener("click", (event) => {
    if (event.target.closest("button")) return;
    imageInput.click();
});
uploadArea.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        imageInput.click();
    }
});
imageInput.addEventListener("change", (event) => {
    if (event.target.files?.[0]) handleFile(event.target.files[0]);
});
for (const eventName of ["dragover", "dragenter"]) {
    uploadArea.addEventListener(eventName, (event) => {
        event.preventDefault();
        uploadArea.classList.add("dragover");
    });
}
for (const eventName of ["dragleave", "drop"]) {
    uploadArea.addEventListener(eventName, (event) => {
        event.preventDefault();
        uploadArea.classList.remove("dragover");
    });
}
uploadArea.addEventListener("drop", (event) => {
    const file = event.dataTransfer.files?.[0];
    if (file) handleFile(file);
});

async function handleFile(file) {
    if (!file.type.startsWith("image/")) {
        showNotice("Choose a PNG, JPG, WEBP, or other image file.");
        return;
    }
    if (file.size > 12 * 1024 * 1024) {
        showNotice("That image is larger than 12 MB. Choose a smaller file.");
        return;
    }

    const formData = new FormData();
    formData.append("image", file);
    uploadArea.classList.add("is-uploading");
    try {
        const response = await fetch("/upload", { method: "POST", body: formData });
        const data = await response.json();
        if (!response.ok || data.error) throw new Error(data.error || "The image could not be uploaded.");

        previewImg.src = data.preview;
        previewImg.classList.add("visible");
        uploadPlaceholder.style.display = "none";
        imageUploaded = true;
        questionInput.disabled = false;
        questionInput.placeholder = "Ask anything about this image…";
        sendBtn.disabled = false;
        chatStatus.innerHTML = "<i></i> Image ready";
        chatStatus.classList.add("ready");
        anchorBox.classList.add("hidden");
        anchorText.textContent = "";
        chatMessages.replaceChildren();
        addMessage("assistant", "Image received. What would you like to know about it?");
        questionInput.focus();
    } catch (error) {
        showNotice(error.message || "Upload failed. Check that the Flask server is running.");
    } finally {
        uploadArea.classList.remove("is-uploading");
        imageInput.value = "";
    }
}

chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    askQuestion();
});

document.querySelectorAll(".suggestion").forEach((button) => {
    button.addEventListener("click", () => {
        questionInput.value = button.dataset.question || "";
        if (imageUploaded) askQuestion();
        else {
            questionInput.focus();
            showNotice("Upload an image first, then try that question.");
        }
    });
});

async function askQuestion() {
    const question = questionInput.value.trim();
    if (!question || !imageUploaded || busy) return;

    busy = true;
    setBusy(true);
    addMessage("user", question);
    questionInput.value = "";
    const loading = addMessage("assistant", "Taking a careful look…", "loading");

    try {
        const response = await fetch("/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question }),
        });
        const data = await response.json();
        loading.remove();
        if (!response.ok || data.error) throw new Error(data.error || "The request could not be completed.");

        addMessage("assistant", data.answer || "I couldn't generate an answer for that question.", data.pressure_detected ? "pressure-alert" : "");
        if (data.anchor) {
            anchorText.textContent = data.anchor;
            anchorBox.classList.remove("hidden");
        }
    } catch (error) {
        loading.remove();
        addMessage("assistant", error.message || "Request failed. Check the Flask and Ollama services.", "pressure-alert");
    } finally {
        busy = false;
        setBusy(false);
        questionInput.focus();
    }
}

function setBusy(value) {
    sendBtn.disabled = value || !imageUploaded;
    questionInput.disabled = value || !imageUploaded;
    sendBtn.querySelector("span").textContent = value ? "…" : "Ask";
}

function addMessage(role, text, extraClass = "") {
    const message = document.createElement("div");
    message.className = `message ${role}`;
    const label = document.createElement("span");
    label.className = "message-label";
    label.textContent = role === "user" ? "YOU" : "CLEARVIEW";
    const bubble = document.createElement("div");
    bubble.className = `bubble ${extraClass}`.trim();
    bubble.textContent = text;
    message.append(label, bubble);
    chatMessages.appendChild(message);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return message;
}

function showNotice(message) {
    addMessage("assistant", message, "pressure-alert");
}

resetBtn.addEventListener("click", async () => {
    resetBtn.disabled = true;
    try {
        await fetch("/reset", { method: "POST" });
    } catch (error) {
        console.error("Session reset failed:", error);
    }
    imageUploaded = false;
    busy = false;
    imageInput.value = "";
    previewImg.removeAttribute("src");
    previewImg.classList.remove("visible");
    uploadPlaceholder.style.display = "";
    questionInput.value = "";
    questionInput.placeholder = "Upload an image to ask a question…";
    questionInput.disabled = true;
    sendBtn.disabled = true;
    sendBtn.querySelector("span").textContent = "Ask";
    anchorBox.classList.add("hidden");
    anchorText.textContent = "";
    chatStatus.innerHTML = "<i></i> Waiting for image";
    chatStatus.classList.remove("ready");
    chatMessages.replaceChildren(document.getElementById("welcomeCard").cloneNode(true));
    // Restore the example question actions on the new welcome card.
    chatMessages.querySelectorAll(".suggestion").forEach((button) => {
        button.addEventListener("click", () => {
            questionInput.value = button.dataset.question || "";
            questionInput.focus();
            showNotice("Upload an image first, then try that question.");
        });
    });
    resetBtn.disabled = false;
});
