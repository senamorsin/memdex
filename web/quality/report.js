'use strict'

const $ = s => document.querySelector(s)
const all = s => [...document.querySelectorAll(s)]
const text = (s, t) => { $(s).textContent = t }
const num = (v, d = 0) => v.toLocaleString('ru-RU', {minimumFractionDigits: d, maximumFractionDigits: d})
const percent = v => num(v * 100) + ' %'
const auc = v => v == null ? '—' : num(v, 3)
const names = {both:'Два «да»', funny:'Смешно', current:'Актуально'}
const methods = {
  mistral_image:'Mistral · картинка', mistral_crop:'Mistral · без краёв',
  qv_image:'Qwen · картинка', qv_joint:'Qwen · картинка и текст',
  bge_ocr:'BGE · текст с картинки', bge_desc:'BGE · описание', bge_meaning:'BGE · смысл шутки',
  nf4_ocr:'Giga · текст с картинки', nf4_desc:'Giga · описание',
  nf4_caption:'Giga · сцена', nf4_meaning:'Giga · смысл шутки',
  image_text:'Mistral и BGE · текст', image_sense:'Mistral и BGE · описание',
  image_giga:'Mistral и Giga · текст', three_views:'Картинка, текст и описание',
  two_vision:'Mistral и Qwen', weak_nish:'Mistral и нишевые мемы',
  weak_cat:'Mistral и «Мёртвый кот»', weak_mix:'Обе папки · вес 25 %',
  weak_light:'Обе папки · вес 10 %', positive_centroid:'Похожесть на одобренные',
  neighbors:'Семь ближайших соседей', svm_rbf:'Mistral и нелинейный SVM',
  character:'Фрагменты слов', writing:'Стиль подписи',
  qwen_judge:'Qwen · оценка без обучения', qwen_learned:'Qwen · оценка с обучением',
}
let study, group = 'top', cursor = 0, expanded = false
function el(tag, value = '', cls = '') {
  const x = document.createElement(tag)
  x.textContent = value
  if (cls) x.className = cls
  return x
}
function intro() {
  const m = study.test.both
  text('#summary', 'Из ' + m.n + ' отложенных мемов тебе понравились и показались актуальными ' + m.positive +
    '. В первой десятке доля выше, но на такой выборке выигрыш может быть случайным.')
  $('#headline').replaceChildren(el('strong', m.top_hits), el('span', 'из ' + m.top_k), el('em', percent(m.top_rate)))
  study.outcomes.forEach((value,i) => {
    const square = el('span', i + 1, value ? 'yes' : '')
    square.title = 'Место ' + (i + 1) + (value ? ' · Два «да»' : ' · Другой ответ')
    square.setAttribute('aria-label',square.title)
    $(i < 10 ? '#top' : '#rest').append(square)
  })
  const hits = study.outcomes.flatMap((v,i) => v && i < 10 ? [i+1] : [])
  text('#ranking', 'Места с двумя «да» в топ-10 — ' + hits.join(', ') +
    '. Во всём тесте таких мемов ' + percent(m.rate) +
    '. При случайном порядке шанс получить не меньше попаданий в десятку — ' + percent(m.top_random_tail) + '.')
  text('#pool', 'Для сравнения отобрано ' + num(study.archive.comparison_pool) +
    ' из ' + num(study.archive.total) + ' мемов. Здесь только проверенные примеры вне слепой подборки.')
  text('#sample', study.n_train + ' карточек для обучения, ' + study.n_test +
    ' для проверки. Прогнозы зафиксированы до открытия контрольных ответов.')
}
function transfer() {
  const t = study.transfer
  if (!t.locked) {
    text('#counterIcon', t.seen ? t.seen + '/' + t.total : t.total)
    text('#transferLead', 'Вперемешку идут 20 мемов из верха рейтинга и 20 случайных. Сравнение откроется после подтверждения ответов.' +
      (t.seen ? ' Уже оценено ' + t.rated + '.' : ''))
    if (t.seen) text('#transferLink', t.seen < t.total ? 'Продолжить ↗' : 'Подтвердить ↗')
    return
  }
  text('#navCta', 'Итоги на базе ↓')
  text('#transferTitle', 'Результаты на базе')
  text('#counterIcon','✓')
  $('#transferLink').hidden = true
  const m=t.stats.both
  const summary=g=>g.valid ? g.yes+' из '+g.valid : 'нет оценок'
  text('#transferLead', 'Два «да» в группе модели — '+summary(m.top)+', среди случайных — '+summary(m.random)+'.')
  const box=$('#arms')
  box.hidden=false
  for (const [k,v] of Object.entries(names)) {
    const rec=t.stats[k]
    const row=el('div','','arm')
    row.append(el('strong',v))
    for (const key of ['top','random']) {
      const col=el('div')
      const a=rec[key]
      const meter=el('progress')
      meter.max=1
      meter.value=a.rate || 0
      const title=key==='top'?'Модель':'Случайные'
      meter.setAttribute('aria-label',title+' · '+v)
      col.append(el('span',title+' · '+summary(a)),meter)
      row.append(col)
    }
    box.append(row)
  }
  let note='Сравнили 20 одобренных мемов из первых 80 в рейтинге с 20 случайными за пределами этой группы.'
  if (m.top.valid<m.top.total || m.random.valid<m.random.total)
    note+=' Пропуски исключены. «Не знаю» учитывается только для юмора.'
  if (m.difference!=null) {
    const points=x=>(x>0?'+':'')+num(100*x,1)
    note+=' Разница по двум «да» составила '+points(m.difference)+' п. п.'
    if (m.difference_ci95) {
      const [low,high]=m.difference_ci95
      note+=' 95%-й интервал для разницы по методу Ньюкомба — от '+points(low)+' до '+points(high)+' п. п.'
    }
    note+=' Двусторонний точный тест Фишера даёт p '+(m.p_two_sided<0.001?'< 0,001':'= '+auc(m.p_two_sided))+'.'
  }
  box.append(el('p',note,'note'))
  if(m.top.ci95 && m.random.ci95) {
    const interval=g=>g.ci95.map(percent).join(' – ')
    box.append(el('p','Интервал 95 % для доли двух «да» у модели — '+interval(m.top)+
      ', у случайной подборки — '+interval(m.random)+'.','note'))
  }
}
function adaptation() {
  const a=study.adaptation
  if (!study.transfer.locked || !a) return
  const total=a.n_mem+a.n_archive
  text('#adaptationTraining','После слепой проверки к '+num(a.n_mem)+' мемам из «Мемача», включая прежний тест, добавили '+
    num(a.n_archive)+' мемов из базы.')
  text('#adaptationLimit','Половину карточек взяли из верхней части рейтинга v1, поэтому результат относится к этой выборке. '+
    'Итоговую v2 на '+num(total)+' примерах ещё предстоит проверить на новых мемах.')
  text('#adaptationOverlap','Сравнили рейтинги на '+num(a.n_unseen)+' мемах вне обучения. Общих мемов в первых двадцатках v1 и v2 — '+
    num(a.shared_top20)+'.')
  const variants=[
    ['v1','v1 · '+num(study.n_train)+' из «Мемача»'],
    ['mem','Только «Мемач» · '+num(a.n_mem)],
    ['archive','Только база · '+num(a.n_archive)],
    ['pooled','v2 · '+num(a.n_mem)+' + '+num(a.n_archive)],
    ['image','Только картинка'],
    ['text','Только текст'],
    ['multimodal','Картинка и текст']
  ]
  const buttons=all('#adaptation [data-cohort]')
  function show(cohort) {
    for (const button of buttons) button.setAttribute('aria-pressed',String(button.dataset.cohort===cohort))
    function row(label, values, format, cls='') {
      const tr=el('tr','',cls)
      const th=el('th',label)
      th.scope='row'
      tr.append(th)
      for (const axis of ['funny','current','both']) tr.append(el('td',format(values[axis])))
      return tr
    }
    const body=$('#adaptation tbody')
    body.replaceChildren()
    for (const [key,label] of variants) {
      if (key==='image') {
        const heading=el('tr')
        const cell=el('th','Одни и те же признаки для обеих шкал · '+num(total)+' мемов')
        cell.colSpan=4
        heading.append(cell)
        body.append(heading)
      }
      body.append(row(label,a.auc[key][cohort],auc,key==='pooled'?'combined':''))
    }
    $('#adaptation tfoot').replaceChildren(row('Число пар',a.pairs[cohort],num))
  }
  for (const button of buttons) button.onclick=()=>show(button.dataset.cohort)
  show('all')
  text('#examples h2','Выбор модели v1')
  $('#adaptation').hidden=false
}
function pairedRatings() {
  const counts=study.paired
  if(!counts) return
  const n=Object.values(counts).reduce((a,b)=>a+b,0)
  if(!n) return
  text('#pairedTitle','Твои ответы по обеим шкалам · '+num(n))
  for (const [k,v] of [
    ['both','Смешно и актуально'],['funny_only','Смешно, но устарело'],
    ['current_only','Не смешно, но актуально'],['neither','Не смешно и устарело']
  ]) {
    const cell=el('div')
    cell.append(el('b',num(counts[k])),el('span',v))
    $('#pairs').append(cell)
  }
  text('#pairsNote','Ответы «смешно» и «актуально» совпали в '+num(counts.both+counts.neither)+
    ' случаях из '+num(n)+'. У модели мало примеров удачных, но устаревших шуток. Включены ответы из обучающей и контрольной частей.')
  $('#paired').hidden=false
}
const tabNote = {
  top:'Примеры с высокими оценками по обеим шкалам.',
  middle:'Мемы около середины общего рейтинга.',
  bottom:'Самые низкие оценки в проверенной подборке.',
  split:'Модель сильно расходится в оценках юмора и актуальности.',
  miss:'Здесь общий прогноз не совпал с твоим ответом. Показаны прошедшие повторную проверку примеры из Мемача.',
}
const currentCards = () => study.cards.filter(c => c.bucket === group)
const outcome = flag => flag ? 'да' : 'нет'
const describe = c => c.actual ? 'Модель — ' + outcome(c.predicted[2]) + ' · Ты — ' + outcome(c.actual[2]) :
  'Место ' + num(c.rank) + ' из ' + num(study.archive.comparison_pool)
function gallery() {
  text('#galleryHint',tabNote[group] + ' Полоски показывают, какой процент ' +
    (group === 'miss' ? 'контрольных мемов' : 'мемов в отборе') + ' модель поставила ниже по каждой шкале.')
  $('#gallery').replaceChildren()
  all('[data-tab]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.tab===group)))
  const list=currentCards()
  $('#stability').hidden = !study.stability || group === 'miss'
  text('#galleryStatus',list.length?'':'В этой группе нет доступных примеров.')
  list.forEach((c,i)=>{
    const card=el('article','','card')
    const pic=el('button','','pic')
    const img=el('img')
    img.alt='Увеличить мем '+(i+1)
    img.loading='lazy'
    img.src='/example/'+c.id
    img.onerror=()=>{pic.disabled=true;img.alt='Изображение недоступно'}
    pic.append(img,el('span','↗','zoom'))
    pic.onclick=()=>openCard(i)
    card.append(pic,el('strong',describe(c),'place'))
    ;['Смешно','Актуально'].forEach((label,j)=>{
      const row=el('div','','measure')
      const meter=el('progress')
      meter.max=100
      meter.value=c.bars[j]
      meter.setAttribute('aria-label',label)
      row.append(el('span',label),meter,el('b',num(c.bars[j])+' %'))
      card.append(row)
    })
    $('#gallery').append(card)
  })
}
function openCard(i) {
  const list=currentCards()
  if (!list.length) return
  cursor=(i+list.length)%list.length
  const c=list[cursor]
  $('#detail').src='/example/'+c.id
  let note = ''
  if (c.actual) note = '   ·   Твой ответ по юмору — '+outcome(c.actual[0])+', по актуальности — '+outcome(c.actual[1])
  else if (c.interval) note = '   ·   Место в 90 % повторных обучений — от '+num(c.interval[0])+' до '+num(c.interval[1])
  text('#detailMeta', (cursor+1)+' / '+list.length+'   ·   '+describe(c)+note)
  const v=$('#viewer')
  if (!v.open) v.showModal()
}
async function hideCard() {
  const target=currentCards()[cursor]
  if (!target || !window.confirm('Скрыть этот мем из отчёта и отметить для проверки?')) return
  $('#hide').disabled=true
  try {
    const r=await fetch('/api/hide/'+target.id,{method:'POST',headers:{'X-Memdex':'rating'}})
    if (!r.ok) throw Error()
    study.cards=study.cards.filter(x=>x.id!==target.id)
    $('#viewer').close()
    gallery()
    text('#galleryStatus','Мем скрыт и отмечен для проверки.')
  } catch {text('#detailMeta','Не удалось скрыть мем. Попробуй ещё раз.')}
  $('#hide').disabled=false
}
function metrics(axis) {
  const m=study.test[axis]
  all('[data-axis]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.axis===axis)))
  const box=$('#metricRows')
  box.replaceChildren()
  for (const [k,name] of [['auc','ROC AUC'],['ap','Average precision'],['balanced_accuracy','Сбалансированная точность'],['top_rate','Попадания в топ-10']]) {
    const row=el('div','','metric')
    const fmt=['auc','ap'].includes(k)?auc:percent
    row.append(el('span',name),el('b',fmt(m[k])),el('small',m.ci95[k].map(fmt).join(' – ')))
    box.append(row)
  }
  text('#baseline', 'Справа указаны 95%-е интервалы. Доля «да» в тесте — '+m.positive+' из '+m.n+' ('+percent(m.rate)+').')
  const matrix=$('#confusion')
  matrix.replaceChildren()
  for (const [k,label] of [['tp','Верное «да»'],['fp','Лишнее «да»'],['fn','Пропущено «да»'],['tn','Верное «нет»']]) {
    const cell=el('div','',k[0]==='t'?'right':'wrong')
    cell.append(el('b',m[k]),el('span',label))
    matrix.append(cell)
  }
  text('#decision', 'Угадано '+m.correct+' из '+m.n+'. Если всегда отвечать «'+outcome(m.train_majority_prediction)+
      '», как чаще было в обучении, получилось бы '+m.train_majority_hits+' из '+m.n+'.')
}
function board() {
  const dev=study.development
  const a=dev.metrics
  const selected=dev.selected
  const shortlist=['mistral_image','image_text','svm_rbf','weak_light','weak_mix','qv_joint','bge_ocr','qwen_judge']
  const order=[...new Set([...shortlist,...Object.keys(a.funny)])]
  text('#selection', 'Здесь ROC AUC на обучающей части. Каждый мем проверялся вне своей обучающей группы 10 раз.')
  text('#choice','В тест пошли '+methods[selected[0]]+' для юмора и '+methods[selected[1]]+' для актуальности. Обе шкалы объединены по меньшей оценке.')
  const body=$('#board tbody')
  body.replaceChildren()
  for (const key of (expanded?order:shortlist)) {
    const row=el('tr')
    row.append(el('td',methods[key]||key))
    ;['funny','current','both'].forEach((k,i)=>{
      const chosen=i<2 && key===selected[i]
      const cell=el('td',auc(a[k][key]?.auc),chosen?'picked':'')
      if(chosen) cell.title='Выбран для закрытого теста'
      row.append(cell)
    })
    body.append(row)
  }
  const last=el('tr','','combined')
  last.append(el('td','Итог · минимум двух шкал'),el('td','—'),el('td','—'),el('td',auc(dev.joint.min_axes.auc),'picked'))
  body.append(last)
  text('#expandBoard',expanded?'Свернуть таблицу ↑':'Все варианты ('+order.length+') ↓')
  $('#expandBoard').setAttribute('aria-expanded',String(expanded))
  text('#notes','Зелёным отмечена выбранная связка. Небольшой выигрыш не был поводом менять простую модель. '+
    'В отдельном опыте '+study.weak_counts.nish_memes+' нишевых мемов и '+study.weak_counts.dead_cat_part1+' из «Мёртвого кота» получили часть веса положительных оценок юмора. Их актуальность неизвестна.')
}
function stability() {
  const s = study.stability
  if (!s) return
  text('#stabilityText','Модель переобучили '+num(s.runs)+' раз, каждый раз набирая '+study.n_train+
    ' примеров с возвращением из обучающей части. Вот что в среднем происходило с мемами из исходной первой двадцатки.')
  for (const [label,x] of [['Сохранили место в топ-20',s.shared],['Остались в верхних 10 %',s.retained]]) {
    const row=el('div','','measure')
    const meter=el('progress')
    meter.max=20
    meter.value=x
    meter.setAttribute('aria-label',label)
    row.append(el('span',label),meter,el('b',num(x,1)+' / 20'))
    $('#stabilityRows').append(row)
  }
}
function extraChecks() {
  $('#paper').hidden=!study.paper
  const checks=study.checks || {}
  const box=$('#checksText')
  if (checks.nested) {
    const n=checks.nested, m=n.metrics.both
    box.append(el('p','В каждом из '+(n.repeats*n.folds)+' разбиений заново выбирали признаки и способ объединения оценок. '+
      'Мемы для проверки каждого выбора заранее откладывали. Для двух «да» ROC AUC всей процедуры составил '+
      auc(m.selection.auc)+', у базового варианта Mistral — '+auc(m.baseline.auc)+'.'))
  }
  if (checks.expanded) {
    const e=checks.expanded, m=e.metrics
    box.append(el('p','В дополнительной проверке использовали '+num(e.origins.nish_memes)+' нишевых мемов и '+
      num(e.origins.dead_cat_part1)+' из «Мёртвого кота». Когда на них приходилось 10 % веса положительных оценок, '+
      'ROC AUC юмора составил '+auc(m.weak_light.auc)+', при 25 % — '+auc(m.weak_mix.auc)+
      '. На одних ручных оценках получилось '+auc(m.baseline.auc)+'.'))
    box.append(el('p','Для сравнения взяли ещё '+num(e.origins.memachh)+' неразмеченных мемов из «Мемача». '+
      'Модель легко отличила две положительные папки от «Мемача» по виду картинок (ROC AUC '+auc(e.source_auc)+
      '). Если судить о юморе только по сходству с этими папками, показатель составит '+auc(m.source_score.auc)+
      '. Если добавить это сходство к признакам изображения при обучении на твоих ответах, получится '+auc(m.stacked_source.auc)+'.'))
  }
  if (box.children.length) {
    box.append(el('p','Здесь использованы только '+study.n_train+' ответов обучающей части. Результат закрытого теста остаётся прежним.'))
    $('#checks').hidden=false
  }
}
function screeningDetails(container, result) {
  const descriptions = {
    profanity:'Мат',sexual:'Сексуальная тематика',drugs:'Наркотики',
    violence:'Жестокое насилие',selfharm:'Самоповреждение',
    alcohol:'Алкоголь',tobacco:'Табак',gambling:'Азартные игры',hate:'Ненависть к группам людей'
  }
  const details=el('details')
  details.append(el('summary','Сколько сигналов по каждой теме'))
  const grid=el('div','','categories')
  for (const header of ['Тема','Есть','Неясно']) grid.append(el('b',header))
  for (const [k,v] of Object.entries(descriptions)) {
    const row=result.categories[k]
    grid.append(el('span',v),el('span',num(row.present||0)),el('span',num(row.unsure||0)))
  }
  details.append(grid)
  details.append(el('p','Одна картинка может попасть в несколько строк. Для дополнительных тем даже явный сигнал отправляет карточку на проверку.','note'))
  if(result.new_queue) {
    const q=result.new_queue
    details.append(el('p','Из ранее доступных мемов на проверку дополнительно попало '+
      num(result.transitions.visible_to_review||0)+'. У '+num((q.only_uncertain_judge||0)+(q.only_judge||0))+
      ' из них единственным источником сигнала была визуальная модель. Эти решения особенно важно перепроверить.','note'))
  }
  if (result.ocr_signals) {
    const r=result.ocr_signals.random_visible
    const filter=result.ocr_check.random_visible
    details.append(el('p','На случайных подписях словарь нашёл '+num(r.ocr.tp)+
      ' из '+num(r.ocr.tp+r.ocr.fn)+' случаев по трём основным темам. С учётом всех сигналов по этим темам — '+
      num(r.all_signals.tp)+'. В '+num(r.confirmed.tp)+' случаях фильтр поставил прямую метку. Остальные скрытые карточки попали на проверку.','note'))
    details.append(el('p','Всего среди '+num(filter.n)+' случайных карточек фильтр скрыл '+num(filter.tp+filter.fp)+
      '. В '+num(filter.fp)+' подписях не было отмечено ни одной из трёх основных тем. Причиной скрытия могло быть само изображение или другая тема. По тексту нельзя оценить долю ошибочно скрытых картинок.','note'))
    if(filter.recall_ci) details.append(el('p','Для доли найденных случаев по тексту интервал 95 % составляет от '+
      percent(filter.recall_ci[0])+' до '+percent(filter.recall_ci[1])+'. Мало примеров, особенно для редких тем.','note'))
  }
  if (result.agreement) {
    const names={'lfm3-vl':'LFM3-VL',qwen3_5:'Qwen3.5'}
    const items=Object.entries(result.agreement).map(([k,v])=>{
      const d=v.visible
      return (names[k]||k)+' — '+(d.first_only+d.second_only)+' из '+d.n+' (совпадений по наличию риска — '+d.both+')'
    })
    details.append(el('p','Число расхождений с Qwen3-VL по наличию сигнала хотя бы одной основной темы на случайных ранее видимых карточках. '+
      items.join(', ')+'. Согласие моделей не измеряет точность.','note'))
  }
  container.append(details)
}
async function screening() {
  const container=$('#moderation')
  try {
    const r=await fetch('/api/screening')
    if(!r.ok) throw Error()
    const result=await r.json()
    container.replaceChildren()
    if (!result.done) {
      const bar=el('progress')
      bar.max=result.total
      bar.value=result.processed
      bar.setAttribute('aria-label','Проверено')
      container.append(el('h3','Проверено '+num(result.processed)+' из '+num(result.total)),bar)
      setTimeout(screening,60000)
    } else {
      const totals=el('div','','totals')
      for (const [k,name] of [['visible','Прошли фильтр'],['review','На проверке'],['adult','Отмечены 18+']]) {
        const item=el('div')
        item.append(el('b',num(result[k])),el('span',name))
        totals.append(item)
      }
      container.append(totals)
      if (result.comparison_pool) {
        const c=result.comparison_pool
        text('#pool','Полный фильтр прошли '+num(c.visible||0)+' из '+num(c.n)+
          ' кандидатов. Места в рейтинге указаны для исходной подборки. Примеры не пересекаются со слепым сравнением.')
      }
      const causes=result.adult_reasons || {}
      container.append(el('p','Среди пометок 18+ зафиксированы мат ('+num(causes.profanity||0)+
        '), сексуальные темы ('+num(causes.sexual||0)+') и наркотики ('+num(causes.drugs||0)+
        '). У одного мема бывает несколько признаков.','note'))
      if (result.followup) {
        container.append(el('p','Итоги учитывают дополнительные проверки написания слов и отдельную оценку надписей. '+
          'Они добавили в очередь ещё '+num(result.followup.added)+' карточек. Результаты аудита ниже относятся к исходной версии фильтра.','note'))
      }
      if (result.ocr_check) {
        const check=result.ocr_check.random_visible
        const difficult=result.ocr_check.challenge
        container.append(el('p','Ассистент отдельно оценил текст подписей без просмотра решений фильтра. Среди '+
          num(check.n)+' случайных читаемых надписей он отметил '+(check.tp+check.fn)+' случаев по трём основным темам. Фильтр скрыл '+check.tp+
          '. В специально подобранной сложной выборке — '+difficult.tp+' из '+(difficult.tp+difficult.fn)+'.','note'))
      }
      if (result.search) {
        const impact=result.search
        container.append(el('p','На '+num(impact.before.n)+' прежних тестовых запросах фильтр дополнительно скрыл '+
          num(impact.newly_held_targets)+' целевых карточек. С ним доля попаданий в первую четвёрку составила бы '+
          num(impact.after['hit@4']*100,2)+' % против исходных '+num(impact.before['hit@4']*100,1)+' %. '+
          'На '+num(impact.before_on_common.n)+' запросах, где цель осталась доступна, доля изменилась с '+
          num(impact.before_on_common['hit@4']*100,1)+' % до '+num(impact.after_on_common['hit@4']*100,1)+' %.','note'))
      }
      screeningDetails(container,result)
    }
    container.append(el('p','Фильтр проверяет изображение и надпись на мат, сексуальные темы, наркотики и другие риски. Спорные случаи скрываются до проверки. Автоматическая пометка 18+ служит внутренним правилом проекта. Поиск применяет дополнительный фильтр при наличии результатов проверки каталога.','note'))
  } catch {container.textContent='Не удалось узнать состояние проверки.'}
}
$('.textLink').onclick=()=>{group='miss';gallery()}
all('[data-tab]').forEach(x=>x.onclick=()=>{group=x.dataset.tab;gallery()})
all('[data-axis]').forEach(x=>x.onclick=()=>metrics(x.dataset.axis))
$('#expandBoard').onclick=()=>{expanded=!expanded;board()}
$('#hide').onclick=hideCard
$('.prev').onclick=()=>openCard(cursor-1)
$('.next').onclick=()=>openCard(cursor+1)
$('.close').onclick=()=>$('#viewer').close()
$('#viewer').onclick=e=>{if(e.target===$('#viewer')) $('#viewer').close()}
$('#viewer').onclose=()=>{$('#detail').removeAttribute('src')}
$('#viewer').onkeydown=e=>{
  if(e.key==='ArrowRight') openCard(cursor+1)
  if(e.key==='ArrowLeft') openCard(cursor-1)
}
async function start() {
  try {
    const reply=await fetch('/api/report')
    if (!reply.ok) throw Error()
    study=await reply.json()
    intro()
    transfer()
    adaptation()
    pairedRatings()
    gallery()
    metrics('both')
    board()
    extraChecks()
    stability()
    screening()
    $('#loading').hidden=true
    $('#ready').hidden=false
    const id=location.hash.slice(1)
    if (id) document.getElementById(id)?.scrollIntoView()
  } catch (e) {
    console.error(e)
    text('#loading','Отчёт не открылся. Обнови страницу или перезапусти локальный сервер.')
  }
}
start()
