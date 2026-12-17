document.documentElement.classList.add('js');

// Preserve shared links to sections of the former README-based home page.
const bookSections = new Set([
  'why-lift', 'key-features', 'architecture', 'crates', 'quick-start',
  'as-a-library', 'export-backends', 'examples', 'contributing', 'roadmap', 'license',
]);
if (bookSections.has(location.hash.slice(1))) {
  location.replace(new URL(`introduction.html${location.hash}`, location.href));
}

const tabs = [...document.querySelectorAll('[role="tab"]')];
function selectTab(tab) {
  for (const item of tabs) {
    const selected = item === tab;
    item.setAttribute('aria-selected', String(selected));
    item.tabIndex = selected ? 0 : -1;
    document.getElementById(item.getAttribute('aria-controls')).hidden = !selected;
  }
}
for (const [index, tab] of tabs.entries()) {
  tab.addEventListener('click', () => selectTab(tab));
  tab.addEventListener('keydown', (event) => {
    const target = event.key === 'ArrowRight' ? tabs[(index + 1) % tabs.length]
      : event.key === 'ArrowLeft' ? tabs[(index + tabs.length - 1) % tabs.length]
      : event.key === 'Home' ? tabs[0] : event.key === 'End' ? tabs.at(-1) : null;
    if (target) {
      event.preventDefault();
      selectTab(target);
      target.focus();
    }
  });
}

const copy = document.querySelector('[data-copy]');
if (copy && navigator.clipboard) {
  copy.addEventListener('click', async () => {
    const source = document.getElementById(copy.dataset.copy);
    const status = document.getElementById('copy-status');
    try {
      await navigator.clipboard.writeText(source.textContent);
      status.textContent = copy.dataset.success;
    } catch {
      status.textContent = copy.dataset.failure;
    }
  });
} else if (copy) {
  copy.hidden = true;
}
