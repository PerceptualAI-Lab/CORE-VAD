(() => {

    // =========================================
    // Framework Steps
    // =========================================

    const steps = [

        // 01. Overview
        {
            title: 'Overview',

            blocks: [
                'CORE-VAD employs the pre-trained MLLM as a frozen encoder for VAD. Parameter-free token pruning reduces temporally redundant and anomaly-irrelevant visual tokens, while single-forward encoding extracts context-discriminative snippet representations. Under video-level supervision, the anomaly head is optimized with a context-aware learning strategy.'
            ],

            regions: []
        },

        // 02. Encoding
        {
            title: 'Encoding',

            blocks: [
                'Given a video, we divide it into L-frame snippets and process each snippet with the generic anomaly-related prompt. The frozen vision encoder and projection layer produce visual tokens, while the prompt is represented as text tokens. The visual tokens preserve spatial and temporal information from the snippet, while the text tokens provide anomaly-related semantic guidance for the language model.'
            ],

            regions: [
                [0.59, 17.44, 26.03, 43.59],
                [2.93, 38.26, 24.17, 80.60],
                [24.90, 47.51, 40.38, 81.14],
                [40.19, 55.69, 53.81, 67.97],
                [53.66, 58.72, 55.42, 71.53]
            ]
        },

        // 03. Token Pruning
        {
            title: 'Parameter-free Token Pruning',

            blocks: [
                'We reduce the visual sequence through two complementary pruning stages without introducing additional trainable parameters. Temporal redundancy pruning removes repetitive visual tokens across frames by comparing patch tokens with an anchor using cosine similarity. Anomaly-aware semantic pruning further compresses the temporally retained tokens by keeping the top-R visual tokens with the highest cosine similarity to the embedding of the “anomaly” token in the generic prompt.'
            ],

            regions: [
                [13.92, 17.62, 53.66, 43.59]
            ],

            detail: 'static/images/token-pruning.svg',

            caption: 'Figure 9. Illustration of the two-stage token pruning process (supplementary material).'
        },

        // 04. MLLM Encoder
        {
            title: 'MLLM as a Discriminative Encoder',

            blocks: [
                'The retained visual tokens are concatenated with the text tokens and processed through a single forward pass of the frozen language model. Following the layer-wise analysis, we extract the last text token representation from the final decoder layer as the snippet-level representation, where anomaly-relevant and context-dependent information is most discriminative.'
            ],

            regions: [
                [53.56, 9.25, 69.43, 71.35],
                [69.43, 64.95, 71.29, 71.53]
            ]
        },

        // 05. Prediction
        {
            title: 'Anomaly Head',

            blocks: [
                'The snippet-level representation is then fed into an anomaly head to predict a snippet-level anomaly score. Under video-level supervision, the anomaly head is optimized with the context-aware learning strategy, while the pre-trained MLLM remains frozen. During inference, the anomaly score is obtained directly from the anomaly head without CD-based selection.'
            ],

            regions: [
                [69.34, 24.02, 74.41, 71.53]
            ]
        },

        // 06. Cumulative Deviation
        {
            title: 'Cumulative Deviation (CD)',

            blocks: [

                'Since snippets within the same abnormal video typically share common visual context, such as the scene and viewpoint, we use their common layer-wise update behavior to define a video-specific representative update direction at each decoder layer.',

                'Let h denote the last text token representation of a snippet at a decoder layer. We first define its normalized layer-wise update direction:',

                {
                    tex: String.raw`
                        \Delta^l_{v,i}
                        =
                        \frac{
                            h^l_{v,i}-h^{l-1}_{v,i}
                        }{
                            \left\|
                            h^l_{v,i}-h^{l-1}_{v,i}
                            \right\|_2+\epsilon
                        }
                    `,
                    number: 2
                },

                'At each decoder layer, we average the update directions of all T snippets and normalize the resulting vector to obtain the video-specific representative update direction:',

                {
                    tex: String.raw`
                        \bar{\Delta}^l_v
                        =
                        \frac{1}{T}
                        \sum_{j=1}^{T}\Delta^l_{v,j},
                        \qquad
                        \mu^l_v
                        =
                        \frac{
                            \bar{\Delta}^l_v
                        }{
                            \left\|\bar{\Delta}^l_v\right\|_2
                            +\epsilon
                        }
                    `,
                    number: 3
                },

                'We then define CD by accumulating the cosine distance between each snippet’s update direction and the video-specific representative update direction over decoder-layer transitions:',

                {
                    tex: String.raw`
                        \mathrm{CD}_{v,i}
                        =
                        \sum_{l=1}^{L}
                        \left[
                            1-\cos\left(
                                \Delta^l_{v,i},
                                \mu^l_v
                            \right)
                        \right]
                    `,
                    number: 4
                },

                'A larger CD indicates that the snippet’s update directions increasingly differ from the video-specific representative update directions across decoder layers.'

            ],

            regions: [
                [55.38, 9.25, 69.43, 86.30],
                [76.46, 2.31, 99.27, 86.83]
            ]
        },

        // 07. Context-Aware MIL Loss
        {
            title: 'Context-Aware MIL (CA-MIL) Loss',

            blocks: [

                'CA-MIL incorporates CD-based selection into standard MIL. For each abnormal video, CA-MIL selects the top-k snippets according to CD, independently of their anomaly scores:',

                {
                    tex: String.raw`
                        \mathcal{I}_{\mathrm{CD}}^k(v^a)
                        =
                        \operatorname{TopK}_k
                        \left(
                            \left\{
                                \mathrm{CD}_{v^a,i}
                            \right\}_{i=1}^{T}
                        \right)
                    `,
                    number: 5
                },

                'Together with the standard MIL score-based set, the CA-MIL objective is defined as:',

               {
    tex: String.raw`
        \mathcal{L}_{\mathrm{CA-MIL}}(v^n,v^a)
        =
        -\frac{1}{T}
        \sum_{i=1}^{T}
        \log(1-s_{v^n,i})
        -\frac{1}{k}
        \left(
            \sum_{i\in\mathcal{I}_{\mathrm{MIL}}^k(v^a)}
            \log s_{v^a,i}
            +
            \lambda
            \sum_{i\in\mathcal{I}_{\mathrm{CD}}^k(v^a)}
            \log s_{v^a,i}
        \right).
    `,
    number: 6
},

                'Here, the normal and abnormal videos are denoted by vⁿ and vᵃ, T is the number of snippets, k is the selection size, s is the anomaly score, and λ weights CD-based supervision.',

                'The MIL term preserves standard multiple instance learning, while the CD term explicitly supervises context-dependent abnormal snippets missed by the MIL top-k selection, guiding the anomaly head toward a context-dependent decision boundary.'

            ],

            regions: [
                [56.25, 70.75, 69.43, 83.95],
                [69.34, 10.68, 75.73, 71.53]
            ]
        }

    ];


    // =========================================
    // DOM Elements
    // =========================================

    const section = document.querySelector('#framework');

    if (!section) return;

    const frame = section.querySelector('#framework-frame');
    const base = frame.querySelector('.base');
    const layer = frame.querySelector('.focus-layer');

    const tabs = [
        ...section.querySelectorAll('[data-step]')
    ];

    const detail = section.querySelector('#step-detail');
    const title = section.querySelector('#step-title');
    const content = section.querySelector('#step-text');

    const prev = section.querySelector('#prev');
    const next = section.querySelector('#next');
    const count = section.querySelector('#step-count');

    let current = 0;
    let renderVersion = 0;
    let mathQueue = Promise.resolve();


    // =========================================
    // Framework Blur and Focus
    // =========================================

    function renderFocus(step) {

        const hasImage =
            !base.hidden &&
            base.complete &&
            base.naturalWidth > 0;

        frame.classList.toggle(
            'is-focused',
            hasImage && step.regions.length > 0
        );

        layer.replaceChildren();

        if (!hasImage) return;

        for (const [left, top, right, bottom] of step.regions) {

            const img = document.createElement('img');

            img.src = base.currentSrc || base.src;
            img.alt = '';

            img.style.position = 'absolute';
            img.style.inset = '0';
            img.style.backgroundColor = 'white';

            img.style.clipPath = `
                inset(
                    ${top}%
                    ${100 - right}%
                    ${100 - bottom}%
                    ${left}%
                )
            `;

            layer.append(img);

        }
    }


    // =========================================
    // Step Description & MathJax Rendering
    // =========================================

    function renderDescription(step) {

        const version = ++renderVersion;

        title.textContent = step.title;

        content.replaceChildren();

        const formulas = [];

        for (const block of step.blocks) {

            // Normal paragraph
            if (typeof block === 'string') {

                const p = document.createElement('p');

                p.textContent = block;

                content.append(p);

                continue;
            }

            // Equation container
            const row = document.createElement('div');

            row.className = 'framework-equation';

            const math = document.createElement('div');

            math.className = 'framework-equation-math';
            math.textContent = block.tex;
            math.dataset.tex = block.tex;

            const number = document.createElement('span');

            number.className = 'framework-equation-number';
            number.textContent = `(${block.number})`;

            row.append(math, number);

            content.append(row);

            formulas.push({
                math,
                tex: block.tex
            });

        }

        // Render LaTeX equations
        if (formulas.length) {

            mathQueue = mathQueue
                .catch(() => {})
                .then(async () => {

                    const mj = window.MathJax;

                    if (!mj?.startup?.promise) return;

                    await mj.startup.promise;

                    for (const { math, tex } of formulas) {

                        if (version !== renderVersion) return;

                        const rendered = await mj.tex2svgPromise(
                            tex,
                            { display: true }
                        );

                        if (
                            version === renderVersion &&
                            math.isConnected
                        ) {
                            math.replaceChildren(rendered);
                        }

                    }

                })
                .catch(err => {
                    console.warn(
                        'Framework math rendering failed:',
                        err
                    );
                });

        }
    }


    // =========================================
    // Step Navigation
    // =========================================

    function selectStep(index) {

        current = Math.max(
            0,
            Math.min(steps.length - 1, index)
        );

        const step = steps[current];

        tabs.forEach(button => {

            button.setAttribute(
                'aria-pressed',
                String(Number(button.dataset.step) === current)
            );

        });

        renderFocus(step);
        renderDescription(step);

        // Additional figure
        detail.hidden = !step.detail;

        if (step.detail) {

            const img = detail.querySelector('img');

            if (img.dataset.asset !== step.detail) {

                img.dataset.asset = step.detail;

                img.dispatchEvent(
                    new Event('asset-refresh')
                );

            }

            detail.querySelector('figcaption').textContent =
                step.caption;
        }

        // Navigation status
        count.textContent =
            `${current + 1} / ${steps.length}`;

        prev.disabled = current === 0;

        next.disabled = current === steps.length - 1;

    }


    // =========================================
    // Event Listeners
    // =========================================

    tabs.forEach(button => {

        button.addEventListener('click', () => {

            selectStep(Number(button.dataset.step));

        });

    });

    prev.addEventListener('click', () => {

        selectStep(current - 1);

    });

    next.addEventListener('click', () => {

        selectStep(current + 1);

    });

    base.addEventListener('asset-state', () => {

        renderFocus(steps[current]);

    });


    // Initialize
    selectStep(0);

})();