(() => {
    "use strict";

    const demo = document.querySelector("#qualitative .qual-demo");
    if (!demo) return;

    // Use the exact uploaded MP4 filenames (GitHub Pages is case-sensitive).
    const examples = [
    {
        "id": "crossing",
        "event": "Crossing Road",
        "context": "in active traffic",
        "label": "abnormal",
        "shift": "Test-time Label Shift\n(Train-time only Normal → Test-time Abnormal)",
        "src": "test-time_NA_crossing_road.mp4"
    },
    {
        "id": "climbing",
        "event": "Climbing",
        "context": "on a high-rise building exterior",
        "label": "abnormal",
        "shift": "Test-time Label Shift\n(Train-time only Normal → Test-time Abnormal)",
        "src": "test-time_NA_climbing.mp4"
    },
    {
        "id": "throwing",
        "event": "Throwing Objects",
        "context": "at a football match (plush toys)",
        "label": "normal",
        "shift": "Test-time Label Shift\n(Train-time only Abnormal → Test-time Normal)",
        "src": "test-time_AN_throwing.mp4"
    },
    {
        "id": "shooting-normal",
        "event": "Shooting",
        "context": "at an outdoor shooting range",
        "label": "normal",
        "shift": "Test-time Label Shift\n(Train-time only Abnormal → Test-time Normal)",
        "src": "test-time-AN_shooting.mp4"
    },
    {
        "id": "dropping",
        "event": "Dropping",
        "context": "from a height above crowded stadium stands",
        "label": "abnormal",
        "shift": "Train-time Label Shift\n(Train-time Normal + Abnormal → Test-time Abnormal)",
        "src": "train_time_drop.mp4"
    },
    {
        "id": "shooting-abnormal",
        "event": "Shooting",
        "context": "on a public street",
        "label": "abnormal",
        "shift": "Train-time Label Shift\n(Train-time Normal + Abnormal → Test-time Abnormal)",
        "src": "train-time_shooting.mp4"
    }
];

    const video = demo.querySelector("#qual-video");
    // Keep qualitative videos muted, without affecting the overview video.
    video.muted = true;
    video.defaultMuted = true;
    video.addEventListener("volumechange", () => {
        if (!video.muted) video.muted = true;
    });
    const shiftTitle = demo.querySelector("#qual-shift-title");
    const eventText = demo.querySelector("#qual-event");
    const contextText = demo.querySelector("#qual-context");
    const labelText = demo.querySelector("#qual-label");
    const labelBlock = demo.querySelector("#qual-label-block");
    const errorText = demo.querySelector("#qual-media-error");
    const videoButtons = [...demo.querySelectorAll("[data-case]")];

    let activeCase = null;

    function selectCase(caseId, autoplay = false) {
        const item = examples.find(example => example.id === caseId);
        if (!item) return;

        for (const button of videoButtons) {
            button.setAttribute("aria-pressed", String(button.dataset.case === item.id));
        }

        shiftTitle.textContent = item.shift;
        eventText.textContent = item.event;
        contextText.textContent = item.context;
        labelText.textContent = item.label === "normal" ? "Normal" : "Abnormal";
        labelBlock.dataset.label = item.label;

        if (activeCase !== item.id) {
            video.pause();
            errorText.hidden = true;
            video.setAttribute("src", "static/videos/" + item.src);
            video.setAttribute("aria-label", item.event + " qualitative result, " + item.label);
            video.load();
        }

        activeCase = item.id;

        if (autoplay) {
            video.muted = true;
            const play = video.play();
            if (play && typeof play.catch === "function") play.catch(() => {});
        }
    }

    videoButtons.forEach(button => {
        button.addEventListener("click", () => selectCase(button.dataset.case, true));
    });

    video.addEventListener("error", () => {
        errorText.hidden = false;
    });
    video.addEventListener("loadedmetadata", () => {
        errorText.hidden = true;
    });

    // Load Video 1 without autoplay.
    selectCase("crossing");
})();
