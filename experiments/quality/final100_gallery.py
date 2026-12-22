"""Export an offline, read-only gallery beside the finished PNG pairs."""

import json
from pathlib import Path


def export(root: Path, rows: list[dict]) -> None:
    """Keep the original indices, including gaps left by failed generations."""
    for row in rows:
        if type(row["index"]) is not int or row["index"] < 0:
            raise ValueError("Expected a non-negative image index")
        for key in ("idea", "final", "flux"):
            score = row["scores"][key]["score"]
            if type(score) is not int or score not in (0, 1, 2):
                raise ValueError(f"Invalid {key} score for image {row['index']}")
    # A caption or observation containing </script> must stay inside the JSON block.
    data = json.dumps(rows, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (root / "index.html").write_text(PAGE.replace("@rows@", data), encoding="utf-8")


PAGE = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; base-uri 'none'">
<link rel="icon" href="data:,">
<title>Memdex · Точность генерации</title>
<style>
:root{--ink:#19191d;--sub:#565660;--rule:#dfdfe1;--lime:#d2fa48;--violet:#5d42bd;--soft:#f4f4f1}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#edede9;font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
a{color:var(--violet);text-underline-offset:3px}
:focus-visible{outline:3px solid #8a67eb;outline-offset:2px}
button,select,input{font:inherit;color:inherit;min-width:0;background:white;min-height:42px;border:1px solid var(--rule);border-radius:12px;padding:6px 12px}
button,select{cursor:pointer}
button{font-weight:650}
button:disabled{opacity:.42;cursor:default}
button:hover:enabled,select:hover{border-color:var(--ink)}
button[aria-pressed=true]{color:white;background:var(--ink)}
h1,h2,h3,p,figure{margin:0}
h1,h2{font-weight:810;letter-spacing:-.05em;line-height:1.08}
h1{font-size:clamp(29px,4.7vw,54px);margin-bottom:10px}
mark{background:linear-gradient(transparent 60%,var(--lime) 60% 94%,transparent 94%);color:inherit}
.row,header,.brand,nav{display:flex;align-items:center;gap:10px}
header{background:var(--ink);color:white;padding:13px max(16px,calc((100% - 1152px)/2));justify-content:space-between}
.brand{font-weight:850;font-size:23px;letter-spacing:-.06em;gap:7px}
.brand svg{height:28px;transform:rotate(-12deg)}
header a{color:var(--lime);font-weight:650;text-decoration:none}
main{width:min(1184px,100%);margin:auto;padding:20px 16px}
section,dialog,.card{background:white;border:1px solid var(--rule);border-radius:20px}
section{padding:clamp(16px,3vw,32px)}
.sub,section p,th span{color:var(--sub);font-size:14px;font-weight:450}
table{width:100%;border-spacing:0;margin:16px 0 8px}
th{text-align:left}
thead th{font-size:14px;font-weight:600}
thead th:nth-child(n+3){width:14%;text-align:center}
.plot{width:26%}
th,td{padding:6px 4px}
tbody th,td{border-top:1px solid var(--rule)}
th span{display:block}
.bar{display:flex;height:14px;border-radius:4px;overflow:hidden;margin-right:12px}
.s2{background:var(--lime)}.s1{background:#d4c7ff}.s0{background:#ffc9bb}
.badge{display:inline-grid;place-items:center;min-width:25px;height:25px;border-radius:7px;color:var(--ink)}
td button{width:100%;min-height:38px;border-color:transparent;background:var(--soft)}
#gallery{display:grid;grid-template-columns:auto 1fr minmax(0,310px) auto;align-items:center;gap:10px;padding:18px 0 12px}
#count{margin-right:12px;font-size:19px;letter-spacing:-.03em}
#reset{background:var(--ink);color:white}
#reset:hover{color:var(--lime)}
#cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(255px,100%),1fr));gap:14px}
.card{padding:0;display:flex;flex-direction:column;text-align:left;overflow:hidden;overflow-wrap:anywhere}
.card:hover{box-shadow:0 6px 16px #19191d14}
.card img{width:100%;aspect-ratio:1;object-fit:contain;background:var(--soft)}
.card .sub{padding:12px 14px 5px;color:var(--violet);font-weight:600;font-size:13px}
.topic{padding:0 14px 14px;line-height:1.3}
.ratings{align-self:stretch;justify-content:space-between;margin-top:auto;border-top:1px solid var(--rule);padding:10px 14px;font-size:13px;gap:4px}
body:has(dialog[open]){overflow:hidden}
dialog{width:min(1100px,96%);max-width:100%;max-height:94dvh;padding:0;color:inherit;overscroll-behavior:contain}
dialog::backdrop{background:#111116b8}
nav{position:sticky;top:0;background:white;padding:10px 18px;border-bottom:1px solid var(--rule)}
nav b{margin-right:auto}
nav button{font-size:20px;line-height:1;min-width:42px}
#close{background:var(--ink);color:white}
.detail{display:grid;grid-template-columns:1fr 1fr;gap:24px;padding:18px;align-items:start;overflow-wrap:anywhere}
figure{position:sticky;top:78px}
figure img{display:block;width:100%;max-height:calc(94dvh - 166px);object-fit:contain;border-radius:14px;background:var(--soft)}
figcaption{margin-top:10px;font-size:14px}
figcaption a{margin-left:auto}
h2{font-size:clamp(22px,2.4vw,30px);margin:5px 0 10px}
#caption{padding:10px 12px;background:var(--soft);border-radius:10px}
h3{font-size:16px;margin:16px 0 4px}
article p{font-size:15px;white-space:pre-wrap}
#timing{display:flex;flex-wrap:wrap;gap:5px 15px}
@media(max-width:980px){
 thead .badge{display:grid;margin:0 auto 3px}
}
@media(max-width:850px){
 #gallery{grid-template-columns:1fr auto}#count{grid-area:1/1}#reset{grid-area:1/2}
 #search,#group{grid-column:1/-1}
 .detail{grid-template-columns:1fr;gap:16px}figure{position:static}
 figure img{max-height:55dvh}
}
@media(max-width:640px){
 main{padding:12px 8px}section{padding:16px 12px}
 th,td{padding:5px 2px}.plot,th span{display:none}
 thead th:nth-child(n+3){width:20%}
 th,td button{font-size:14px}thead th{font-size:11px}
 nav,.detail{padding:10px}nav,figcaption{gap:5px}
 figcaption button{padding:6px 9px}
}
</style>
</head>
<body>
<header>
 <div class="brand"><svg aria-hidden="true" viewBox="0 0 32 32"><circle cx="16" cy="16" r="15" fill="#d2fa48"/><path d="M11 9v4m10-4v4M8 18q7 13 16 0" fill="none" stroke="#19191d" stroke-width="2.7" stroke-linecap="round"/></svg>memdex</div>
 <a href="#gallery">К галерее ↓</a>
</header>
<main>
 <section>
  <h1>Точность <mark>генерации</mark></h1>
  <p>На каждую карточку приходится одна независимая оценка ChatGPT. Юмор не оценивали. Люди не выставляли баллы, модели не обучали.</p>
  <table aria-label="Распределение оценок по всей выборке">
   <thead><tr>
    <th scope="col">Смысл передан?</th><th scope="col" class="plot">Доля примеров</th>
    <th scope="col"><b class="badge s2">2</b> Полностью</th>
    <th scope="col"><b class="badge s1">1</b> Частично</th>
    <th scope="col"><b class="badge s0">0</b> Нет</th>
   </tr></thead>
   <tbody id="summary"></tbody>
  </table>
  <p>В таблице указано число примеров во всей выборке. Нажмите на число для отбора. Можно сочетать оценки разных блоков.</p>
 </section>
 <div id="gallery">
  <strong id="count" role="status"></strong>
  <input id="search" type="search" placeholder="Поиск по номеру или тексту" aria-label="Поиск по номеру или тексту">
  <select id="group" aria-label="Группа тем"><option value="">Все группы</option></select>
  <button id="reset">Сбросить</button>
 </div>
 <div id="cards"></div>
 <p id="empty" hidden>Нет подходящих мемов. Измените запрос или сбросьте фильтры.</p>
</main>
<dialog id="viewer" aria-labelledby="topic">
 <nav aria-label="Просмотр отобранных мемов">
  <b id="number"></b>
  <button id="prev" aria-label="Предыдущий мем">←</button>
  <button id="next" aria-label="Следующий мем">→</button>
  <button id="close" aria-label="Закрыть" autofocus>×</button>
 </nav>
 <div class="detail">
  <figure>
   <a id="zoom" target="_blank" rel="noopener"><img id="image" alt=""></a>
   <figcaption class="row">
    <button id="meme">Мем</button><button id="bg">Чистый фон</button>
    <a id="png" target="_blank" rel="noopener">PNG ↗</a>
   </figcaption>
  </figure>
  <article>
   <p class="sub" id="category"></p>
   <h2 id="topic"></h2>
   <p id="caption"></p>
   <div id="evidence"></div>
   <h3>Описание сцены</h3><p id="prompt"></p>
   <h3 id="language"></h3><p id="flux_prompt" lang="en"></p>
   <p class="sub" id="translation" hidden></p>
   <h3>Время генерации</h3><p id="timing"></p>
  </article>
 </div>
</dialog>
<script type="application/json" id="rows">@rows@</script>
<script>
const $ = id => document.getElementById(id);
const rows = JSON.parse($("rows").textContent);
const blocks = [
  ["idea", "Идея", "Сцена и подпись сохраняют тему?"],
  ["final", "Готовый мем", "Понятна ли ситуация по мему?"],
  ["flux", "Фон", "Рисунок соответствует описанию?"]
];
const groups = {
  character:"Герой и место", action:"Действие", relation:"Взаимное положение и контраст",
  everyday:"Повседневность", outcome:"Результат события"
};
const stages = {total_s:"Всего", idea_s:"Идея", translation_s:"Перевод", queue_s:"Очередь", render_s:"Рендер"};
const fidelity = {equivalent:"Смысл сохранён", minor:"Изменилась деталь", material:"Изменился смысл"};
const viewer = $("viewer");
const filters = new Map();
let visible = [], position = 0;
const number = row => String(row.index).padStart(3, "0");
const normalize = text => text.toLowerCase().replaceAll("ё", "е");

function node(tag, text = "", className = "") {
  const el = document.createElement(tag);
  el.className = className;
  el.textContent = text;
  return el;
}
function badge(score) {
  return node("b", score, "badge s" + score);
}
for (const [key, title] of Object.entries(groups)) $("group").add(new Option(title, key));
for (const [key, title, check] of blocks) {
  const tr = $("summary").insertRow();
  const label = node("th", title);
  label.scope = "row";
  label.append(node("span", check));
  tr.append(label);
  const plot = tr.insertCell();
  plot.className = "plot";
  const bar = node("div", "", "bar");
  plot.append(bar);
  for (const score of [2, 1, 0]) {
    const count = rows.filter(row => row.scores[key].score === score).length;
    const part = node("div", "", "s" + score);
    part.style.flex = count;
    bar.append(part);
    const button = node("button", count);
    button.setAttribute("aria-label", title + ", оценка " + score + ", примеров " + count);
    button.setAttribute("aria-pressed", "false");
    button.disabled = !count;
    button.onclick = () => {
      const active = filters.get(key) === score;
      if (active) filters.delete(key);
      else filters.set(key, score);
      for (const item of tr.querySelectorAll("button"))
        item.setAttribute("aria-pressed", item === button && !active);
      refresh();
    };
    tr.insertCell().append(button);
  }
}

function card(row, index) {
  const button = node("button", "", "card");
  const img = node("img");
  img.alt = "";
  img.loading = "lazy";
  img.src = number(row) + ".png";
  const ratings = node("span", "", "ratings row");
  for (const [key, title] of blocks) {
    const item = node("span", (key === "final" ? "Мем" : title) + " ");
    item.append(badge(row.scores[key].score));
    ratings.append(item);
  }
  button.append(img, node("span", "№ " + number(row) + " · " + groups[row.group], "sub"),
                node("span", row.topic, "topic"), ratings);
  button.onclick = () => show(index);
  return button;
}
function refresh() {
  const query = normalize($("search").value.trim());
  const group = $("group").value;
  visible = rows.filter(row => {
    if (group && row.group !== group) return false;
    for (const [key, score] of filters) if (row.scores[key].score !== score) return false;
    const texts = [number(row), row.topic, row.prompt, row.caption, row.flux_prompt, row.translation_evidence || "",
                   ...blocks.map(([key]) => row.scores[key].evidence)];
    return texts.some(text => normalize(text).includes(query));
  });
  $("count").textContent = "Мемы · " + visible.length + " из " + rows.length;
  $("cards").replaceChildren(...visible.map(card));
  $("empty").hidden = visible.length > 0;
}
$("search").oninput = $("group").onchange = refresh;
$("reset").onclick = () => {
  filters.clear();
  for (const button of $("summary").querySelectorAll("button")) button.setAttribute("aria-pressed", "false");
  $("search").value = $("group").value = "";
  refresh();
};

function picture(background) {
  const row = visible[position];
  const path = number(row) + (background ? "-bg.png" : ".png");
  $("image").src = $("zoom").href = $("png").href = path;
  $("image").alt = background ? row.prompt : row.topic;
  $("bg").setAttribute("aria-pressed", background);
  $("meme").setAttribute("aria-pressed", !background);
}
function show(index) {
  if (!visible[index]) return;
  position = index;
  const row = visible[index];
  $("prev").disabled = index === 0;
  $("next").disabled = index === visible.length - 1;
  $("number").textContent = "№ " + number(row);
  $("category").textContent = groups[row.group];
  for (const field of ["topic", "prompt", "caption", "flux_prompt"]) $(field).textContent = row[field];
  $("language").textContent = "Запрос к FLUX · " + (row.translated ? "с переводом" : "без перевода");
  $("flux_prompt").lang = row.translated ? "en" : "ru";
  $("translation").hidden = !row.translation_label;
  $("translation").textContent = row.translation_label
    ? fidelity[row.translation_label] + ". " + row.translation_evidence : "";
  $("evidence").replaceChildren();
  for (const [key, title] of blocks) {
    const {score, evidence} = row.scores[key];
    const h = node("h3", title + " ");
    h.append(badge(score));
    $("evidence").append(h, node("p", evidence));
  }
  $("timing").replaceChildren();
  for (const [field, title] of Object.entries(stages))
    $("timing").append(node("span", title + " " + String(row[field]).replace(".", ",") + " с"));
  picture(false);
  if (!viewer.open) viewer.showModal();
  viewer.scrollTop = 0;
}
$("bg").onclick = () => picture(true);
$("meme").onclick = () => picture(false);
$("close").onclick = () => viewer.close();
$("prev").onclick = () => show(position - 1);
$("next").onclick = () => show(position + 1);
viewer.onkeydown = event => {
  if (event.key === "ArrowLeft") show(position - 1);
  if (event.key === "ArrowRight") show(position + 1);
};
refresh();
</script>
</body>
</html>
"""
