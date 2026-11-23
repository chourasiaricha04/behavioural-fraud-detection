// Mouse / touch pattern task.
// 8 targets appear one after another; the user clicks (or taps) each one,
// then drags a "slide to confirm" handle. Works with a mouse, a finger or a pen
// (Pointer Events). Only timings and positions are recorded.
//
// Usage:  const task = new PointerTask(document.getElementById("box"), data => { ... });
//         task.start();   task.reset();

class PointerTask {
    constructor(container, onDone, options = {}) {
        this.container = container;
        this.onDone = onDone;
        this.targetCount = options.targets || 8;
        this.onProgress = options.onProgress || (() => {});
        this.build();
        this.reset();
    }

    build() {
        this.container.classList.add("ptask");
        this.container.innerHTML = `
            <div class="ptask-area">
                <div class="ptask-hint">Press <strong>Start</strong>, then click / tap each blue circle as it appears.</div>
                <div class="ptask-target" hidden></div>
            </div>
            <div class="ptask-slider" hidden>
                <div class="ptask-track"><span>Slide to confirm →</span><div class="ptask-handle">›</div></div>
            </div>
            <div class="ptask-bar">
                <button type="button" class="ptask-start">Start</button>
                <span class="ptask-status"></span>
            </div>`;
        this.area = this.container.querySelector(".ptask-area");
        this.target = this.container.querySelector(".ptask-target");
        this.hint = this.container.querySelector(".ptask-hint");
        this.slider = this.container.querySelector(".ptask-slider");
        this.track = this.container.querySelector(".ptask-track");
        this.handle = this.container.querySelector(".ptask-handle");
        this.startButton = this.container.querySelector(".ptask-start");
        this.status = this.container.querySelector(".ptask-status");

        this.startButton.addEventListener("click", () => this.start());

        // Mouse path between a target appearing and the click
        this.area.addEventListener("pointermove", e => {
            if (this.current && !this.current.down) {
                this.current.path.push([e.timeStamp, e.clientX, e.clientY]);
            }
        });

        this.target.addEventListener("pointerdown", e => {
            e.preventDefault();
            if (!this.current || this.current.down) return;
            this.device = this.device || e.pointerType;
            const rect = this.target.getBoundingClientRect();
            this.current.down = e.timeStamp;
            this.current.downX = e.clientX;
            this.current.downY = e.clientY;
            this.current.cx = rect.left + rect.width / 2;
            this.current.cy = rect.top + rect.height / 2;
            this.current.r = rect.width / 2;
        });

        this.target.addEventListener("pointerup", e => {
            if (!this.current || !this.current.down || this.current.up) return;
            this.current.up = e.timeStamp;
            this.targets.push(this.current);
            this.current = null;
            this.target.hidden = true;
            this.onProgress(this.targets.length, this.targetCount + 1);
            this.status.textContent = `Targets: ${this.targets.length} / ${this.targetCount}`;
            if (this.targets.length < this.targetCount) {
                setTimeout(() => this.nextTarget(), 250 + Math.random() * 350);
            } else {
                this.showSlider();
            }
        });

        // Slide to confirm
        this.handle.addEventListener("pointerdown", e => {
            if (this.slider.hidden || this.dragDone) return;
            e.preventDefault();
            this.handle.setPointerCapture(e.pointerId);
            this.drag = { path: [[e.timeStamp, e.clientX, e.clientY]], startX: e.clientX };
        });
        this.handle.addEventListener("pointermove", e => {
            if (!this.drag || this.dragDone) return;
            this.drag.path.push([e.timeStamp, e.clientX, e.clientY]);
            const max = this.track.clientWidth - this.handle.offsetWidth - 8;
            const offset = Math.max(0, Math.min(max, e.clientX - this.drag.startX));
            this.handle.style.transform = `translateX(${offset}px)`;
            if (offset >= max - 2) this.finishDrag(e);
        });
        this.handle.addEventListener("pointerup", e => {
            if (!this.drag || this.dragDone) return;
            this.drag = null;
            this.handle.style.transform = "translateX(0)";
            this.status.textContent = "Drag the handle all the way to the right.";
        });
    }

    reset() {
        this.targets = [];
        this.current = null;
        this.drag = null;
        this.dragDone = false;
        this.device = null;
        this.target.hidden = true;
        this.slider.hidden = true;
        this.hint.hidden = false;
        this.handle.style.transform = "translateX(0)";
        this.startButton.hidden = false;
        this.startButton.textContent = "Start";
        this.status.textContent = "";
        this.result = null;
    }

    start() {
        this.reset();
        this.startButton.hidden = true;
        this.hint.hidden = true;
        this.status.textContent = `Targets: 0 / ${this.targetCount}`;
        this.nextTarget();
    }

    nextTarget() {
        const size = 44;
        const w = this.area.clientWidth, h = this.area.clientHeight;
        const x = 10 + Math.random() * (w - size - 20);
        const y = 10 + Math.random() * (h - size - 20);
        this.target.style.left = x + "px";
        this.target.style.top = y + "px";
        this.target.hidden = false;
        this.current = { shown: performance.now(), path: [], down: null, up: null };
    }

    showSlider() {
        this.slider.hidden = false;
        this.status.textContent = "Now slide the handle to confirm.";
    }

    finishDrag(e) {
        this.dragDone = true;
        this.drag.path.push([e.timeStamp, e.clientX, e.clientY]);
        this.result = {
            device: this.device || e.pointerType || "mouse",
            targets: this.targets.map(t => ({
                shown: t.shown, down: t.down, up: t.up,
                cx: t.cx, cy: t.cy, r: t.r, downX: t.downX, downY: t.downY,
                path: t.path.slice(-300)
            })),
            drag: { path: this.drag.path.slice(-500) }
        };
        this.status.textContent = "Pattern recorded ✓";
        this.startButton.hidden = false;
        this.startButton.textContent = "Redo";
        this.onProgress(this.targetCount + 1, this.targetCount + 1);
        this.onDone(this.result);
    }
}
