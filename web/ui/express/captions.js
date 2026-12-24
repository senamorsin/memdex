// Shots with large type in the middle of the film carry their own captions.
const cues = [
  [0.42, 3.16, 'Векторизация запроса'],
  [3.81, 7.02, 'Отправка на сервер'],
  [7.34, 9.46, 'Распаковка запроса'],
  [16.72, 18.37, 'Упаковка топ-4'],
  [18.53, 20.95, 'Доставка результатов'],
  [21.08, 22.38, 'Распаковка мемов']
]

export function caption(c, t, font, mobile = false, portraitAspect = 0) {
  const cue = cues.find(([start, end]) => t >= start && t < end)
  if (!cue) return
  const [start, until, label] = cue
  // On phones the leading pair of photos floats through the caption area.
  const end = portraitAspect && cue === cues.at(-1) ? 22.05 : until
  if (t >= end) return
  const progress = (t - start) / (end - start)
  const fade = Math.min(1, (t - start) / 0.21, (end - t) / 0.15)
  const back = t > 15
  const accent = back ? '#c6afff' : '#d2fa48'
  c.save()
  c.globalAlpha = fade
  c.font = '670 38px ' + font + ',sans-serif'
  c.letterSpacing = '-1.2px'
  const boxWidth = Math.ceil(c.measureText(label).width) + 126
  if (portraitAspect) {
    const scale = Math.min(1.28, 912 / boxWidth)
    c.translate((1080 - boxWidth * scale) / 2, (1080 / portraitAspect) * 0.12 - 28 * (1 - fade))
    c.scale(scale, scale)
  } else {
    c.translate(65, 969 + 32 * (1 - fade))
    if (mobile) c.scale(1.43, 1.43)
  }
  c.lineWidth = 2
  c.strokeStyle = '#ffffff3b'
  c.fillStyle = '#101019e8'
  c.beginPath()
  c.roundRect(0, -46, boxWidth, 92, 46)
  c.fill()
  c.stroke()
  c.lineCap = 'round'
  c.lineWidth = 5
  c.strokeStyle = '#ffffff36'
  c.beginPath()
  c.arc(49, 0, 21, 0, 2 * Math.PI)
  c.stroke()
  c.strokeStyle = accent
  c.beginPath()
  c.arc(49, 0, 21, -Math.PI / 2, (progress * 2 - 0.5) * Math.PI)
  c.stroke()
  c.fillStyle = accent
  c.beginPath()
  c.arc(49, 0, 6, 0, 2 * Math.PI)
  c.fill()
  c.textAlign = 'left'
  c.textBaseline = 'middle'
  c.fillStyle = '#fafaf6'
  c.fillText(label, 92, 0)
  c.restore()
}
