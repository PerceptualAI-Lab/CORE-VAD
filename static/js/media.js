// An absent asset is normal in the code-only starter. Keep the placeholder visible.
for (const img of document.querySelectorAll('img[data-asset]')) {
    const placeholder = img.nextElementSibling;
    function show(loaded) {
        img.hidden = !loaded;
        if (placeholder?.classList.contains('image-placeholder')) placeholder.hidden = loaded;
        img.dispatchEvent(new Event('asset-state'));
    }
    function loadAsset() {
        show(false);
        if (placeholder?.classList.contains('image-placeholder')) {
            placeholder.dataset.imagePlaceholder = img.dataset.asset;
        }
        img.src = img.dataset.asset;
    }
    img.addEventListener('load', () => show(true));
    img.addEventListener('error', () => show(false));
    img.addEventListener('asset-refresh', loadAsset);
    loadAsset();
}

// When an MP4 file is added at the configured path, show its native video player.
for (const slot of document.querySelectorAll('[data-video]')) {
    const video = slot.querySelector('video');
    const fallback = slot.querySelector('.media-fallback');
    video.addEventListener('loadedmetadata', () => {
        video.hidden = false;
        fallback.hidden = true;
    });
    video.addEventListener('error', () => {
        video.hidden = true;
        fallback.hidden = false;
    });
    video.src = slot.dataset.video;
    video.load();
}
