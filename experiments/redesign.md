# Поиск и создание мемов в Memdex

## Что определило новый макет

- [Исследование Tuch и соавторов](https://research.google/pubs/the-role-of-visual-complexity-and-prototypicality-regarding-first-impression-of-websites-working-towards-understanding-aesthetic-judgments/) связывает первое впечатление с визуальной сложностью страницы и привычностью её структуры. При открытии Memdex в центре экрана одна крупная строка поиска. Два персонажа обрамляют заголовок. После запроса заголовок и иллюстрации скрываются, освобождая место для ответов.
- [Рекомендации USWDS для поиска](https://designsystem.digital.gov/components/search/) помогли расставить приоритеты. Строка поиска и кнопка отправки сразу видны. Запрос остаётся доступным для правки. Примеры зависят от выбранного способа поиска. Их можно сменить, сохранив свой текст.
- [WCAG 2.2](https://www.w3.org/TR/WCAG22/) использовали как ориентир для видимого фокуса, размеров кнопок и вёрстки на узком экране. На телефоне основные разделы доступны на нижней панели. Декоративные изображения скрыты от программ экранного доступа. Настройка уменьшения движения отключает переходы и анимацию.

На главной браузер получает сведения о каталоге и доступных фильтрах. Карточки появляются после запроса, выбора примера, тега или эмоции. Ссылки на отдельные мемы, результаты поиска и сохранённые подборки по-прежнему открываются напрямую.

## Анимации генератора

При подготовке переходов использованы [Animate](https://github.com/emilkowalski/skills/blob/main/skills/animate/SKILL.md) и [Choreograph](https://github.com/emilkowalski/skills/blob/main/skills/choreograph/SKILL.md) Эмиля Ковальски. В интерфейсе работают CSS, SVG и Canvas. Браузер не загружает сторонних библиотек.

| Событие | Анимация | Время |
|---|---|---|
| «Придумать» или «Ещё вариант» | Появляется игровое поле. Клавиши и касания работают с первого кадра | 240 мс |
| Ожидание черновика | Карандаш рисует улыбку на листе блокнота | Цикл 3,8 с |
| Приземление | Кот пружинит на лапах. Область столкновений остаётся прежней | 140 мс |
| Черновик готов | Появляются отметка готовности, сцена, подпись и стили | Весь переход занимает 295 мс |

При включённом в системе уменьшении движения карандаш и фон игры неподвижны. Прыжки и препятствия остаются управляемыми. Анимация ожидания в игре останавливается, когда поле уходит за экран.

## Как проверить

При работающем локальном сервере на порту 8731 запустите `.venv/bin/python experiments/site_check.py --search-only`. Проверка Firefox использует временный профиль. Она проверяет отсутствие запросов картинок из коллекции при первом открытии, смену подсказок, поиск, фильтры, просмотр мемов, избранное, историю и мобильную навигацию. Снимки сохраняются в `results/site/`.

Для проверки игры запустите `python -m experiments.runner_check` в окружении с Playwright и Chromium. Проверка имитирует ответы генератора и проходит сценарии очереди, запуска игры, прыжков, паузы, повторной игры, получения мема и ошибки генерации.

Сценарий `python -m experiments.idea_check` проверяет игру во время генерации идеи, включая повторный запрос, переход в галерею и обратно, одновременное завершение картинки и возврат к полям черновика. На ширине 320 пикселей включено уменьшение движения.

Проверки в браузерах охватывают поведение интерфейса и вёрстку. Впечатления пользователей в этом проекте отдельно не измерялись.

## Иллюстрации

Два мема по краям заголовка остаются на своих местах при перемешивании подсказок. Оба файла хранятся локально в формате WebP.

- Слева расположен [«67»](../web/ui/six-seven.webp). [Кадр из каталога Imgflip](https://imgflip.com/meme/621135347/67-kid) узнаваем по [ролику Cam Wilder](https://www.youtube.com/watch?v=yd4Zdpl5qBA&t=804s). Цифры наложены в HTML.
- Справа расположены [«Воздуханы»](../web/ui/vozduhany.webp). Предоставленный файл `air.png` уже был в формате WebP. Изображение размером 845 × 563 пикселя сохранено без перекодирования и показывается целиком.

Встроенный инструмент ImageGen создал [реакции для пустой выдачи](../web/ui/reactions.webp) и [персонажей для генератора](../web/ui/mascots.webp). В игре кот, город, препятствия и бонусы отрисовываются средствами Canvas.

### Промпт ImageGen для реакций

> Design a single transparent PNG sprite sheet of FOUR original internet reaction meme animal cutouts. A 2 by 2 square grid on a SQUARE canvas. These are hilariously awkward real-looking photo memes from the early internet, very visibly low quality and scuffed. Like pictures of actual pets taken on a 2005 webcam and reposted 300 times as JPEGs. Each cutout is a different photo. Strong lo-fi 100 pixel digital camera look, crunchy staircase pixelation, aliasing, comical wide-angle perspective, blocky compression artifacts, amateur flash, a little overexposed, vivid, rough edges. No illustration, no drawing, no plush dolls, no 3D render. Just like extremely funny real animal photos in a group chat, one well-defined absurd facial expression each. Cut out the silhouettes, NO backgrounds. No people.
> TOP LEFT: enormous close-up wide-eyed surprised orange and white cat, seen from below, eyes extremely round and spread apart, big pink nose, tiny vertical round O open mouth of shock, tiny ears, tilts slightly right.
> TOP RIGHT: an absurd, very close, white short-haired dog with little brown ears and big black nose, eyes squeezed to slits doing a giant goofy toothy human-like grinning wheeze laughing uncontrollably, face turned slightly left.
> BOTTOM LEFT: an extremely round cream tan hamster looking right with tiny shiny dark eyes, holding both tiny front paws anxiously against its open screaming mouth, as if in total disbelief.
> BOTTOM RIGHT: close-up of a ridiculously extremely grumpy dark gray tabby cat, ears sideways, squinting at the viewer with deeply unimpressed green-yellow eyes and downturned mouth looking a bit left.
> EACH head (short chest fluff at most) completely isolated on real transparent alpha. All four equally large, compact, readable at 64px, one per quadrant, occupying about 85 percent of that quadrant's width and height, centered on its exact quadrant center. Leave perfectly CLEAR empty channels in the middle horizontally and vertically. Nothing touches an edge. Completely separate irregular silhouettes like a bad copy-paste Photoshop cutout. No boxes, shadows, frames, or outlines. NO props, NO logos or text, captions, letters, emojis or other elements anywhere.

### Промпт ImageGen для генератора

> Create one premium 3D illustration sprite sheet in horizontal landscape aspect ratio 2:1 on a genuinely transparent alpha background, for a playful design-led meme search website. Exactly TWO independent floating mascot busts, both wholly visible including outlines, each in its own half, separated by a CLEAR EMPTY VERTICAL STRIP at x=50%, nothing overlaps the center. Camera close up, same scale, the two fill their own square regions. No typography, letters, symbols, backdrop, shadow on floor, props beyond described. LEFT square: an extremely endearing slightly goofy orange ginger tabby plush kitty head with fluffy fur, pale muzzle and two tiny paws, pink triangle nose, pointy ears, wide curious round black shiny eyes, surprised tiny O mouth. Leans toward the right. One paw holds a real chunky round black-rimmed magnifying glass in front of one eye, lens visibly enlarges the eye, glossy black handle points diagonally down. RIGHT square: soft tactile bright violet shaggy round fluffy little pompom creature head with no ears, wearing sleek lime green vinyl over-ear headphones, popping huge white cartoon eyes with black pupils looking slightly left and an open laughing black smile with tiny pink tongue, unruly fur sticking upward. Both have a mischievous and witty internet reaction energy, designer toy quality, expertly art directed like a tactile brand identity by a top animation design studio, extremely detailed hair and fuzz, softbox highlights, beautifully modeled, slightly asymmetrical poses, ultra readable clean silhouettes, saturated on transparent. No legs or torsos, no drawn outlines, no other elements.
