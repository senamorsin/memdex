import * as T from '../express/three.module.js'
import { makeFactory } from './factory.js'
import { makeFlow } from './flow.js'
import { chase, returnPixel } from './cat.js'

const mix = (a, b, u) => a + (b - a) * u
function smooth(a, b, t) {
  const u = Math.min(1, Math.max(0, (t - a) / (b - a)))
  return u * u * (3 - 2 * u)
}
const lime = '#d4ff42'

function surface(canvas) {
  const scale = Math.min(canvas.width, canvas.height) / 1080
  const c = canvas.getContext('2d')
  c.setTransform(scale, 0, 0, scale, 0, 0)
  return { c, w: canvas.width / scale, h: canvas.height / scale, scale }
}

const subtitles = [
  [0.18, 2.56, 'Последний пиксель', 'Как FLUX создаёт картинку'],
  [2.56, 5.36, 'Кодируем запрос', 'Текстовый энкодер превращает слова в векторы'],
  [5.36, 7.94, 'Задаём условия', 'Описание и стиль направляют генерацию'],
  [7.94, 10.08, 'Начинаем с шума', 'В скрытом пространстве пока случайные числа'],
  [10.08, 12.62, 'Сверяемся с запросом', 'FLUX предсказывает направление сдвига признаков'],
  [12.62, 14.35, 'Шаг за шагом', 'Сдвигаем признаки и повторяем расчёт'],
  [14.35, 16.09, 'Декодер VAE', 'Превращает признаки в пиксели'],
  [16.09, 17.65, 'Одного не хватает…'],
  [17.65, 19.35, 'Держи кота!']
]
function captions({ c, w, h }, t, photo) {
  const index = subtitles.findIndex(([a, b]) => t >= a && t < b)
  if (index < 0) return
  const [a, b, title, detail] = subtitles[index]
  const sub = index === 2 && photo ? 'Текст, стиль и фото направляют генерацию' : detail
  const mobile = w < h
  const size = mobile ? 43 : 32
  const opacity = smooth(a, a + 0.17, t) * (1 - smooth(b - 0.14, b, t))
  c.save()
  if (t > 8 && t < 16) {
    c.save()
    c.globalAlpha = smooth(8, 8.45, t) * (1 - smooth(15.68, 16, t))
    c.translate(w / 2, mobile ? h * 0.16 : 81)
    c.font = '720 ' + (mobile ? 34 : 25) + 'px Memdex, sans-serif'
    c.textAlign = 'center'
    c.fillStyle = '#120e26cf'
    c.beginPath()
    c.roundRect(mobile ? -204 : -155, -34, mobile ? 408 : 310, 62, 32)
    c.fill()
    c.fillStyle = lime
    c.fillText('На примере кота', 0, 7)
    c.restore()
  }
  const shade = c.createLinearGradient(0, h * 0.62, 0, h)
  shade.addColorStop(0, 'rgba(7,4,21,0)')
  shade.addColorStop(0.7, 'rgba(7,4,21,.78)')
  shade.addColorStop(1, 'rgba(7,4,21,.94)')
  c.globalAlpha = smooth(0.18, 0.6, t) * (1 - smooth(19, 19.35, t))
  c.fillStyle = shade
  c.fillRect(0, 0.62 * h, w, 0.38 * h)
  c.globalAlpha = opacity
  c.textAlign = 'center'
  c.font = '530 ' + size + 'px Memdex, sans-serif'
  let lines = []
  if (sub) {
    let line = ''
    for (const word of sub.split(' ')) {
      if (c.measureText(line + word).width > w * 0.9) {
        lines.push(line.trim())
        line = ''
      }
      line += word + ' '
    }
    lines.push(line.trim())
  }
  const bottom = h - (mobile ? h * 0.085 : 67) + 26 * (1 - opacity)
  const y = bottom - lines.length * size * 1.31
  c.shadowColor = 'rgba(7,4,21,.7)'
  c.shadowBlur = 10
  c.fillStyle = '#f7f4ff'
  lines.forEach((line, i) => c.fillText(line, w * 0.5, y + (i + 1) * size * 1.31, w * 0.92))
  c.font = '870 ' + (index === 0 || !sub ? 83 : 60) * (mobile ? 1.14 : 1) + 'px Memdex, sans-serif'
  c.fillStyle = index === 0 || !sub ? lime : '#fff'
  c.fillText(title, w * 0.5, y - 10, w * 0.92)
  c.restore()
}

// Only the illustrative sequence needs a GPU. The game and the reveal are 2D.
export function createFilm(canvas, options) {
  const frame = surface(canvas)
  const { c, w, h } = frame
  const aspect = w / h
  const renderer = new T.WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'high-performance' })
  const release = () => {
    renderer.dispose()
    renderer.forceContextLoss()
  }
  try {
    renderer.setSize(canvas.width, canvas.height, false)
    renderer.outputColorSpace = T.SRGBColorSpace
    renderer.toneMapping = T.ACESFilmicToneMapping
    const config = { ...options, T, renderer, aspect }
    const factory = makeFactory(config)
    const flow = makeFlow(config)
    const still = document.createElement('canvas')
    const runner = document.querySelector('#runner-play canvas')
    let released = false
    const dispose = () => {
      if (!released) {
        released = true
        release()
      }
    }
    function draw(t) {
      c.save()
      c.clearRect(0, 0, w, h)
      if (t < 15.8) {
        if (renderer.getContext().isContextLost()) throw new Error('WebGL unavailable')
        if (t < 8.2) {
          factory(t)
          c.drawImage(renderer.domElement, 0, 0, w, h)
        }
        if (t >= 7.8) {
          flow(t - 7.8)
          c.globalAlpha = smooth(7.8, 8.2, t)
          c.drawImage(renderer.domElement, 0, 0, w, h)
        }
      } else if (t < 19.5) {
        if (!released) {
          flow(8)
          still.width = canvas.width
          still.height = canvas.height
          still.getContext('2d').drawImage(renderer.domElement, 0, 0)
          dispose()
        }
        chase({ ...frame, t: t - 15.8, still, runner })
      } else {
        // Pull back from the game texture to the same live canvas in the document.
        const k = smooth(19.5, 20, t)
        const rect = runner.getBoundingClientRect()
        const width = Math.min(0.9 * w, 1.4 * h)
        c.globalAlpha = 1 - k
        c.fillStyle = '#120e26'
        c.fillRect(0, 0, w, h)
        c.globalAlpha = 1 - smooth(19.83, 20, t)
        c.imageSmoothingEnabled = false
        c.drawImage(
          runner,
          mix((w - width) / 2, (rect.left * w) / innerWidth, k),
          mix((h - width / 2) / 2, (rect.top * h) / innerHeight, k),
          mix(width, (rect.width * w) / innerWidth, k),
          mix(width / 2, (rect.height * h) / innerHeight, k)
        )
      }
      c.restore()
      captions(frame, t, options.reference)
    }
    return { draw, dispose }
  } catch (err) {
    release()
    throw err
  }
}

function smile(c, x, y, t) {
  const k = smooth(2.3, 2.57, t) * (1 - smooth(3.05, 3.36, t))
  if (!k) return
  const glasses = smooth(2.59, 2.9, t)
  c.save()
  c.translate(x, y + 17 * (1 - k))
  const s = k * (1 + 0.12 * Math.sin(k * Math.PI))
  c.scale(s, s)
  c.rotate(-0.21 + 0.12 * (1 - glasses))
  c.fillStyle = lime
  c.strokeStyle = '#100a1f'
  c.lineWidth = 8
  c.beginPath()
  c.arc(0, 0, 71, 0, Math.PI * 2)
  c.fill()
  c.stroke()
  c.fillStyle = c.strokeStyle
  c.lineCap = 'round'
  c.beginPath()
  c.arc(0, 2, 41, 0.15 * Math.PI, 0.85 * Math.PI)
  c.stroke()
  for (const x of [-21, 21]) {
    c.beginPath()
    c.ellipse(x, -14, 6, 12, 0, 0, Math.PI * 2)
    c.fill()
  }
  c.globalAlpha *= smooth(0, 0.28, glasses)
  c.translate(0, -84 * (1 - glasses))
  c.fillRect(-67, -32, 134, 9)
  for (const x of [-32, 32]) {
    c.beginPath()
    c.roundRect(x - 27, -30, 54, 39, [4, 4, 18, 18])
    c.fill()
    c.strokeStyle = '#fff'
    c.lineWidth = 4
    c.beginPath()
    c.moveTo(x + 3, -9)
    c.lineTo(x + 13, -20)
    c.stroke()
  }
  c.restore()
}

function burst(c, x, y, side, t) {
  c.save()
  c.globalAlpha *= 1 - smooth(2.63, 3.24, t)
  const z = t - 1.12
  for (let i = 0; i < 97; i++) {
    const a = i * 2.39996
    const r = side * (0.58 + ((i * 29) % 37) / 35) * (1 - Math.exp(-z * 3))
    c.save()
    c.translate(x + r * Math.cos(a), y + r * Math.sin(a) + 95 * z * z - 104 * z)
    c.rotate(a + z * (i % 10))
    c.scale(1, Math.cos(a + z * 6))
    c.fillStyle = [lime, '#ff978d', '#915dff', '#fff', '#ffb332'][i % 5]
    c.fillRect(-6, -11, 12, 23)
    c.restore()
  }
  c.restore()
}

// Isolate the exact server lettering once. With low-res postprocessing the
// edges can also include a few nearby compression pixels. Always end on the PNG.
function extractLettering(result, background) {
  const layer = document.createElement('canvas')
  const w = (layer.width = result.naturalWidth)
  const h = (layer.height = result.naturalHeight)
  const ctx = layer.getContext('2d', { willReadFrequently: true })
  ctx.drawImage(background, 0, 0, w, h)
  const clean = ctx.getImageData(0, 0, w, h).data
  ctx.drawImage(result, 0, 0)
  const text = ctx.getImageData(0, 0, w, h)
  const pixels = text.data
  let changed = 0
  for (let i = 0; i < pixels.length; i += 4) {
    if (pixels[i] === clean[i] && pixels[i + 1] === clean[i + 1] && pixels[i + 2] === clean[i + 2])
      pixels[i + 3] = 0
    else changed++
  }
  // Full-body layouts reframe the entire image to make room for the text.
  // Only separate captions when the underlying picture remained aligned.
  if (changed > w * h * 0.5) return null
  ctx.putImageData(text, 0, 0)
  return layer
}

export function createReveal(canvas, result, background) {
  const stage = surface(canvas)
  const { c, w, h } = stage
  const mosaic = document.createElement('canvas')
  mosaic.width = mosaic.height = 25
  const lettering = background && extractLettering(result, background)
  const photo = lettering ? background : result
  mosaic.getContext('2d').drawImage(photo, 0, 0, 25, 25)
  const side = Math.min(w * 0.81, h * 0.71)
  const x = w / 2,
    y = h * 0.505
  const glow = c.createRadialGradient(x, y, 0, x, y, side * 1.1)
  glow.addColorStop(0, '#7951d7')
  glow.addColorStop(0.58, '#372167')
  glow.addColorStop(1, '#120e26')
  return (t) => {
    const target = result.getBoundingClientRect()
    const exit = smooth(3.23, 4, t)
    const bg = 1 - smooth(3.18, 3.98, t)
    const entry = smooth(0, 0.35, t)
    c.clearRect(0, 0, w, h)
    c.save()
    c.globalAlpha = bg
    c.fillStyle = glow
    c.fillRect(0, 0, w, h)
    c.save()
    c.translate(x, y)
    c.lineWidth = 2
    c.strokeStyle = '#c3a0ff36'
    for (let i = 0; i < 19; i++) {
      const r = (side * ((i + t * 1.38) % 19)) / 6
      c.beginPath()
      c.ellipse(0, 0, r, r * 0.96, t * 0.3, 0, Math.PI * 2)
      c.stroke()
    }
    c.restore()
    if (t > 1.12) burst(c, x, y, side, t)
    c.restore()
    c.save()
    c.globalAlpha = entry
    const press = 1 + 0.056 * Math.sin(Math.PI * smooth(1.12, 1.65, t))
    const W = mix(side * press, (target.width * w) / innerWidth, exit)
    const H = mix(side * press, (target.height * h) / innerHeight, exit)
    const X = mix(x - W / 2, (target.left * w) / innerWidth, exit)
    const Y = mix(y - H / 2, (target.top * h) / innerHeight, exit)
    c.beginPath()
    c.roundRect(X, Y, W, H, Math.min(25, W * 0.1, H * 0.1))
    c.save()
    c.shadowColor = '#090521a3'
    c.shadowBlur = 45
    c.shadowOffsetY = 16
    c.fillStyle = '#1c1032'
    c.fill()
    c.restore()
    c.save()
    c.clip()
    if (t < 1.72) {
      c.imageSmoothingEnabled = false
      c.drawImage(mosaic, X, Y, W, H)
      c.imageSmoothingEnabled = true
      c.fillStyle = '#1108288a'
      c.fillRect(X, Y, W, H)
      c.fillStyle = '#160e26'
      c.strokeStyle = lime
      c.lineWidth = 4
      c.fillRect(x - 25, y - 25, 50, 50)
      c.strokeRect(x - 25, y - 25, 50, 50)
    }
    if (t > 1.12) {
      if (t < 1.72) {
        const radius = side * 0.86 * smooth(1.12, 1.72, t)
        c.beginPath()
        c.arc(x, y, radius, 0, Math.PI * 2)
        c.strokeStyle = lime
        c.lineWidth = 14
        c.stroke()
        c.clip()
      }
      if (lettering && t < 2.57) {
        c.drawImage(background, X, Y, W, H)
        for (const top of [true, false]) {
          const k = smooth(top ? 1.68 : 1.89, top ? 2.36 : 2.57, t)
          if (k === 0) continue
          c.save()
          c.globalAlpha *= Math.min(1, k * 3)
          c.beginPath()
          c.rect(X, Y + (top ? 0 : H * 0.5), W, H * 0.5)
          c.clip()
          c.drawImage(lettering, X, Y + (top ? -1 : 1) * 0.32 * H * (1 - k), W, H)
          c.restore()
        }
      } else c.drawImage(result, X, Y, W, H)
    }
    c.restore()
    if (t < 1.66) returnPixel({ ...stage, t, x, y, side })
    smile(c, x + side * 0.47, y - side * 0.47, t)
    c.restore()
  }
}
