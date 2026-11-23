// Continuous behavioural monitoring for the Demo Bank pages (account, transfer).
// Every 10 seconds the browser sends a summary of mouse / touch / keyboard use.
// Only timings and pointer positions are sent - never the text that was typed.

(function () {
    const WINDOW_MS = 10000;
    let moves = [], clicks = [], strokes = [], keys = [];
    let device = null, lastMove = 0, mouseDown = null, stroke = null;
    const keyDown = new Map();

    const badge = document.getElementById("monitorBadge");
    const overlay = document.getElementById("lockOverlay");

    // ---- capture
    document.addEventListener("pointermove", e => {
        if (e.pointerType === "mouse") {
            device = "mouse";
            if (e.timeStamp - lastMove >= 16) {           // ~60 samples per second
                moves.push([Math.round(e.timeStamp), e.clientX, e.clientY]);
                lastMove = e.timeStamp;
            }
        } else if (stroke) {
            stroke.path.push([Math.round(e.timeStamp), e.clientX, e.clientY]);
        }
    }, { passive: true });

    document.addEventListener("pointerdown", e => {
        device = e.pointerType === "mouse" ? "mouse" : "touch";
        if (e.pointerType === "mouse") mouseDown = e.timeStamp;
        else stroke = { path: [[Math.round(e.timeStamp), e.clientX, e.clientY]] };
    }, { passive: true });

    document.addEventListener("pointerup", e => {
        if (e.pointerType === "mouse" && mouseDown !== null) {
            clicks.push([Math.round(mouseDown), Math.round(e.timeStamp)]);
            mouseDown = null;
        } else if (stroke) {
            stroke.path.push([Math.round(e.timeStamp), e.clientX, e.clientY]);
            strokes.push(stroke);
            stroke = null;
        }
    }, { passive: true });

    // Key timings only (no key values are stored)
    document.addEventListener("keydown", e => {
        if (e.repeat || !e.target.matches("input, textarea")) return;
        keyDown.set(e.code || e.key, e.timeStamp);
    });
    document.addEventListener("keyup", e => {
        const down = keyDown.get(e.code || e.key);
        if (down !== undefined) {
            keys.push([Math.round(down), Math.round(e.timeStamp)]);
            keyDown.delete(e.code || e.key);
        }
    });

    // ---- status badge
    function showState(result) {
        if (!badge) return;
        const state = result.state;
        const labels = {
            learning: `Learning your normal behaviour (${result.learned || 0}/${result.needed || 6})`,
            normal: "Behaviour normal",
            unusual: "Unusual behaviour – watching",
            locked: "Session locked",
        };
        badge.className = "monitor " + state;
        badge.querySelector(".state").textContent = labels[state] || "Monitoring";
        const parts = [];
        if (result.k_match != null) parts.push(`Keyboard ${result.k_match}%`);
        if (result.m_match != null) parts.push(`Mouse ${result.m_match}%`);
        if (result.t_match != null) parts.push(`Touch ${result.t_match}%`);
        if (result.risk_score != null && state !== "learning") parts.push(`Risk ${result.risk_score}/100`);
        badge.querySelector(".detail").textContent = parts.join(" · ");
        if (state === "locked") showLock(result);
    }

    function showLock(result) {
        if (!overlay) return;
        overlay.hidden = false;
        const reasons = overlay.querySelector(".lock-reasons");
        reasons.innerHTML = "";
        (result.reasons || []).forEach(r => {
            const li = document.createElement("li");
            li.textContent = r;
            reasons.appendChild(li);
        });
        if (result.demo_otp) overlay.querySelector(".lock-otp").textContent = result.demo_otp;
    }

    if (overlay) {
        overlay.querySelector(".lock-button").addEventListener("click", async () => {
            const msg = overlay.querySelector(".lock-message");
            const response = await fetch("/api/session/unlock", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ code: overlay.querySelector(".lock-input").value })
            });
            const result = await response.json().catch(() => ({ error: "Server error" }));
            if (response.ok) {
                overlay.hidden = true;
                overlay.querySelector(".lock-input").value = "";
                msg.textContent = "";
                showState({ state: "normal" });
            } else {
                msg.textContent = result.error;
                if (result.next) setTimeout(() => location.href = result.next, 1500);
            }
        });
    }

    // ---- send a window every 10 s
    async function send() {
        if (!moves.length && !clicks.length && !strokes.length && !keys.length) return;
        const payload = { device: device || "mouse", moves, clicks, strokes, keys };
        moves = []; clicks = []; strokes = []; keys = [];
        try {
            const response = await fetch("/api/session/window", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            if (response.status === 401) { location.href = "/login"; return; }
            showState(await response.json());
        } catch (e) { /* network hiccup: try again next window */ }
    }

    async function initial() {
        try {
            const response = await fetch("/api/session/status");
            if (response.status === 401) { location.href = "/login"; return; }
            showState(await response.json());
        } catch (e) {}
    }

    initial();
    setInterval(send, WINDOW_MS);
    window.addEventListener("pagehide", () => {
        // send what is left before leaving the page
        if (moves.length || strokes.length || keys.length) {
            navigator.sendBeacon("/api/session/window", new Blob(
                [JSON.stringify({ device: device || "mouse", moves, clicks, strokes, keys })],
                { type: "application/json" }));
        }
    });

    window.BankMonitor = { showState };
})();
