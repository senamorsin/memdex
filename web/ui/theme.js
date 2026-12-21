'use strict'

// Run before paint on both search and comparison pages.
;(() => {
 const system = matchMedia('(prefers-color-scheme: dark)')
 const root = document.documentElement
 let choice
 function apply(value) {
  choice = value === 'light' || value === 'dark' ? value : null
  const dark = choice ? choice === 'dark' : system.matches
  root.dataset.theme = dark ? 'dark' : 'light'
  const button = document.getElementById('theme')
  if (!button) return
  button.title = dark ? 'Включить светлую тему' : 'Включить тёмную тему'
  const icon = button.querySelector('use')
  if (icon) {
   button.setAttribute('aria-pressed', String(dark))
   icon.setAttribute('href', dark ? '#sun' : '#moon')
  } else button.textContent = dark ? 'Светлая тема' : 'Тёмная тема'
 }
 try { choice = localStorage.getItem('memdex:theme') } catch {}
 apply(choice)
 document.addEventListener('DOMContentLoaded', () => {
  apply(choice)
  document.getElementById('theme').onclick = () => {
   apply(root.dataset.theme === 'dark' ? 'light' : 'dark')
   try { localStorage.setItem('memdex:theme', choice) } catch {}
  }
 })
 system.addEventListener('change', () => apply(choice))
 window.addEventListener('storage', e => {
  if (e.key === 'memdex:theme' || e.key === null) apply(e.newValue)
 })
})()
