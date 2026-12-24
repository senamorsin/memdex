// Enhance the catalogue independently of search, recommendations and the film.
;(() => {
  const body = document.body
  const status = document.getElementById('status')
  const notice = document.getElementById('query-notice')
  const footer = document.querySelector('main > footer')
  if (!status || !footer || !notice || document.documentElement.hasAttribute('data-sirius')) return

  // Keep the description on the input. The original, visible notices are also
  // the fallback in browsers without native light dismissal and focus handling.
  if ('showPopover' in HTMLElement.prototype) {
    const about = document.createElement('button')
    about.className = 'catalogue-about'
    about.type = 'button'
    about.title = 'О поиске и коллекции'
    about.setAttribute('aria-labelledby', 'status catalogue-title')
    about.innerHTML = '<svg aria-hidden="true" viewBox="0 0 20 20"><circle cx="10" cy="10" r="8"/><path d="M10 9v5M10 6v.2"/></svg>'
    const panel = document.createElement('div')
    panel.id = 'catalogue-info'
    panel.popover = 'auto'
    panel.innerHTML = '<strong id="catalogue-title">О поиске и коллекции</strong><p></p><p></p><div></div>'
    about.popoverTargetElement = panel
    status.before(about)
    about.prepend(status)
    body.append(panel)
    panel.addEventListener('beforetoggle', event => {
      if (event.newState !== 'open') return
      const [privacy, filter] = panel.querySelectorAll('p')
      privacy.textContent = notice.textContent
      filter.textContent = footer.querySelector('span')?.textContent || ''
      const links = [...footer.querySelectorAll('a:not([hidden])')].map(link => {
        const copy = link.cloneNode(true)
        copy.removeAttribute('id')
        return copy
      })
      panel.lastElementChild.replaceChildren(...links)
      const bottom = about.getBoundingClientRect().bottom
      panel.style.top = Math.max(12, Math.min(bottom + 6, innerHeight * 0.32)) + 'px'
    })
    window.addEventListener('memdex:results-change', () => {
      if (panel.matches(':popover-open')) panel.hidePopover()
    })
  }
})()
