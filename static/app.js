const PHRASE = "the quick brown fox jumps over the lazy dog";
const REQUIRED_SAMPLES = 5;

let activeUsername = "";
let capturedEvents = [];
let activeKeys = new Map();
let savedSamples = 0;

const registerForm = document.getElementById("registerForm");
const usernameInput = document.getElementById("username");
const enrollmentPanel = document.getElementById("enrollmentPanel");
const typingBox = document.getElementById("typingBox");

const registerMessage = document.getElementById("registerMessage");
const sampleMessage = document.getElementById("sampleMessage");


// ---------------------------------------------------------------- helpers

function resetCapture(message = "Capture reset. Type the phrase again.") {
    capturedEvents = [];
    activeKeys.clear();
    typingBox.value = "";
    sampleMessage.textContent = message;
    typingBox.focus();
}

function updateProgress(count) {
    savedSamples = count;
    document.getElementById("sampleCount").textContent = count;
    document.getElementById("progressBar").style.width =
        Math.min(count / REQUIRED_SAMPLES, 1) * 100 + "%";
}

// Show the verification panel only when THIS user has a trained model
function showVerificationIfReady(modelReady) {
    const panel = document.getElementById("verificationPanel");
    if (panel && modelReady) {
        panel.hidden = false;
    }
}


// ---------------------------------------------------------------- register

registerForm.addEventListener("submit", async function (event) {
    event.preventDefault();

    const username = usernameInput.value.trim().toLowerCase();

    try {
        const response = await fetch("/api/register", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                username,
                password: (document.getElementById("password") || {}).value || ""
            })
        });

        const result = await response.json();

        if (!response.ok) {
            registerMessage.textContent = result.error;
            return;
        }

        activeUsername = result.username;
        document.getElementById("activeUsername").textContent = activeUsername;

        // Existing users keep their saved samples
        updateProgress(result.sample_count);

        enrollmentPanel.hidden = false;
        registerMessage.textContent = result.message;

        if (result.sample_count >= REQUIRED_SAMPLES) {
            resetCapture("Enrollment complete. You can verify below, or add more samples.");
        } else {
            resetCapture("Type the phrase for sample " + (result.sample_count + 1) + ".");
        }

        showVerificationIfReady(result.model_ready);
        showPointerPanel(result);
        refreshStatus();

    } catch (error) {
        registerMessage.textContent = "Could not connect to the server.";
    }
});


// ---------------------------------------------------------------- enrollment capture

// Record key press times
typingBox.addEventListener("keydown", function (event) {
    if (event.key.length !== 1 || event.repeat) {
        return;
    }

    const eventData = {
        key: event.key.toLowerCase(),
        down: performance.now(),
        up: null,
        code: event.code
    };

    capturedEvents.push(eventData);
    activeKeys.set(event.code, eventData);

    sampleMessage.textContent =
        "Recording keystrokes: " + capturedEvents.length + " / " + PHRASE.length;
});

// Record key release times
typingBox.addEventListener("keyup", function (event) {
    const eventData = activeKeys.get(event.code);

    if (eventData) {
        eventData.up = performance.now();
        activeKeys.delete(event.code);
    }
});

// Reset if the user edits the phrase after typing
typingBox.addEventListener("input", function () {
    if (typingBox.value.length < capturedEvents.length) {
        capturedEvents = [];
        activeKeys.clear();
        sampleMessage.textContent =
            "Text was edited. Please reset and type the phrase again.";
    }
});


// ---------------------------------------------------------------- save sample

document.getElementById("saveSampleButton").addEventListener(
    "click",
    async function () {
        if (!activeUsername) {
            sampleMessage.textContent = "Please register first.";
            return;
        }

        if (typingBox.value !== PHRASE) {
            sampleMessage.textContent =
                "The phrase must match exactly. Please reset and try again.";
            return;
        }

        if (activeKeys.size > 0) {
            sampleMessage.textContent = "Release all keys before saving.";
            return;
        }

        if (capturedEvents.some(item => item.up === null)) {
            sampleMessage.textContent =
                "Some key timings are incomplete. Please reset and retry.";
            return;
        }

        try {
            const response = await fetch("/api/enroll", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    username: activeUsername,
                    typed_text: typingBox.value,
                    events: capturedEvents.map(item => ({
                        key: item.key,
                        down: item.down,
                        up: item.up
                    }))
                })
            });

            const result = await response.json();

            if (!response.ok) {
                sampleMessage.textContent = result.error;
                return;
            }

            updateProgress(result.sample_count);
            console.log("Extracted typing features:", result.features);

            if (result.model_ready) {
                resetCapture(
                    "Sample " + result.sample_count +
                    " saved. Model trained! Scroll down to test verification."
                );
                showVerificationIfReady(true);
            } else {
                resetCapture(
                    "Sample " + result.sample_count + " saved. Type the phrase again for sample " +
                    (result.sample_count + 1) + "."
                );
            }

            refreshStatus();

        } catch (error) {
            sampleMessage.textContent =
                "Could not save sample. Check the Flask server.";
        }
    }
);

document.getElementById("resetButton").addEventListener("click", function () {
    resetCapture();
});


// ---------------------------------------------------------------- status

async function refreshStatus() {
    try {
        const url = activeUsername
            ? "/api/status?username=" + encodeURIComponent(activeUsername)
            : "/api/status";

        const response = await fetch(url);
        const result = await response.json();

        document.getElementById("statusOutput").textContent =
            JSON.stringify(result, null, 2);

    } catch (error) {
        document.getElementById("statusOutput").textContent =
            "Could not load system status.";
    }
}

document.getElementById("refreshStatusButton").addEventListener("click", refreshStatus);
refreshStatus();


// ---------------------------------------------------------------- verification

const verificationBox = document.getElementById("verificationBox");
const verificationMessage = document.getElementById("verificationMessage");

let verificationEvents = [];
let verificationKeys = new Map();

function resetVerification(message = "Verification reset.") {
    verificationEvents = [];
    verificationKeys.clear();
    verificationBox.value = "";
    document.getElementById("verificationResult").hidden = true;
    verificationMessage.textContent = message;
}

verificationBox.addEventListener("keydown", function (event) {
    if (event.key.length !== 1 || event.repeat) return;

    const item = {
        key: event.key.toLowerCase(),
        down: performance.now(),
        up: null
    };

    verificationEvents.push(item);
    verificationKeys.set(event.code, item);

    verificationMessage.textContent =
        "Recording keystrokes: " + verificationEvents.length + " / " + PHRASE.length;
});

verificationBox.addEventListener("keyup", function (event) {
    const item = verificationKeys.get(event.code);

    if (item) {
        item.up = performance.now();
        verificationKeys.delete(event.code);
    }
});

verificationBox.addEventListener("input", function () {
    if (verificationBox.value.length < verificationEvents.length) {
        verificationEvents = [];
        verificationKeys.clear();
        verificationMessage.textContent =
            "Text was edited. Please reset and type the phrase again.";
    }
});

document.getElementById("verifyButton").addEventListener("click", async function () {
    if (!activeUsername) {
        verificationMessage.textContent = "Please register / load a user first.";
        return;
    }

    if (verificationBox.value !== PHRASE) {
        verificationMessage.textContent = "Please type the exact phrase.";
        return;
    }

    if (verificationKeys.size > 0) {
        verificationMessage.textContent = "Release all keys first.";
        return;
    }

    if (
        verificationEvents.length !== PHRASE.length ||
        verificationEvents.some(item => item.up === null)
    ) {
        verificationMessage.textContent =
            "Incomplete capture. Please reset and type again.";
        return;
    }

    try {
        const response = await fetch("/api/verify", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                username: activeUsername,
                typed_text: verificationBox.value,
                events: verificationEvents
            })
        });

        const result = await response.json();

        if (!response.ok) {
            verificationMessage.textContent = result.error;
            return;
        }

        document.getElementById("verificationResult").hidden = false;
        document.getElementById("prediction").textContent = result.prediction;
        document.getElementById("riskScore").textContent = result.risk_score;
        document.getElementById("decision").textContent = result.decision;
        document.getElementById("decisionMessage").textContent = result.message;

        // Show WHY the system decided this (optional element)
        const reasonsList = document.getElementById("reasons");
        if (reasonsList) {
            reasonsList.innerHTML = "";
            result.reasons.forEach(function (text) {
                const li = document.createElement("li");
                li.textContent = text;
                reasonsList.appendChild(li);
            });
        }
        console.log("Verification details:", result);

        verificationMessage.textContent = "Behavioural verification completed.";
        refreshStatus();

    } catch (error) {
        verificationMessage.textContent =
            "Could not connect to the verification service.";
    }
});

document.getElementById("resetVerification").addEventListener("click", function () {
    resetVerification();
});


// ---------------------------------------------------------------- start over

// Deletes this user's samples + model so they can enroll again (optional button)
const resetProfileButton = document.getElementById("resetProfileButton");
if (resetProfileButton) {
    resetProfileButton.addEventListener("click", async function () {
        if (!activeUsername) {
            sampleMessage.textContent = "Please register / load a user first.";
            return;
        }

        const response = await fetch("/api/reset_profile", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ username: activeUsername })
        });
        const result = await response.json();

        if (!response.ok) {
            sampleMessage.textContent = result.error;
            return;
        }

        updateProgress(0);
        document.getElementById("verificationPanel").hidden = true;
        resetCapture(result.message);
        refreshStatus();
    });
}


// ---------------------------------------------------------------- mouse / touch pattern enrollment

function setPointerCounts(mouse, touch) {
    document.getElementById("mouseCount").textContent = mouse;
    document.getElementById("touchCount").textContent = touch;
}

function showPointerPanel(result) {
    const panel = document.getElementById("pointerPanel");
    if (!panel) return;
    panel.hidden = false;
    setPointerCounts(result.mouse_samples || 0, result.touch_samples || 0);
}

const pointerContainer = document.getElementById("pointerTask");
if (pointerContainer && typeof PointerTask !== "undefined") {
    const pointerMessage = document.getElementById("pointerMessage");
    const enrollTask = new PointerTask(pointerContainer, async data => {
        if (!activeUsername) {
            pointerMessage.textContent = "Please register / load a user first.";
            return;
        }
        try {
            const response = await fetch("/api/enroll_pointer", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ username: activeUsername, task: data })
            });
            const result = await response.json();
            if (!response.ok) {
                pointerMessage.textContent = result.error;
                return;
            }
            const counter = document.getElementById(result.device === "mouse" ? "mouseCount" : "touchCount");
            counter.textContent = Math.min(result.count, 3);
            pointerMessage.textContent = result.ready
                ? result.device.charAt(0).toUpperCase() + result.device.slice(1) + " profile trained (" + result.count + " patterns). You can add more for better accuracy."
                : result.message + " Press Redo for pattern " + (result.count + 1) + " of 3.";
            refreshStatus();
        } catch (error) {
            pointerMessage.textContent = "Could not save the pattern. Check the Flask server.";
        }
    });
}

// Reset also clears the pattern counters
if (resetProfileButton) {
    resetProfileButton.addEventListener("click", () => setPointerCounts(0, 0));
}
