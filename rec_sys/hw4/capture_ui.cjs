// Проверка и настоящие скриншоты локальной программы через Playwright.
// PLAYWRIGHT_MODULE задаёт путь к установленному пакету playwright.
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const path = require('node:path');

(async () => {
  const browser = await chromium.launch({channel: 'chrome', headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1680, height: 1800}, deviceScaleFactor: 1});
    const settle = () => page.waitForTimeout(1200);
    await page.goto('http://127.0.0.1:8504');
    const calculate = page.getByRole('button', {name: 'Рассчитать рекомендации', exact: true});
    await calculate.waitFor();
    await settle();
    await calculate.click();
    await page.getByText('Самый рейтинговый товар', {exact: true}).waitFor();
    await settle();
    await page.screenshot({path: path.join(__dirname, 'screenshots/01_excel_recommendations.png'), fullPage: true});
    await page.getByRole('tab', {name: 'Ход расчёта', exact: true}).click();
    await page.getByText('3. Прогноз оценки и решение', {exact: true}).waitFor();
    await page.getByText('Прогноз = 5.0000 + (-1.8878) / 0.9439 = 3.0000', {exact: true}).waitFor();
    await settle();
    await page.screenshot({path: path.join(__dirname, 'screenshots/02_excel_calculation.png'), fullPage: true});
    await page.getByRole('tab', {name: 'Матрицы', exact: true}).click();
    await settle();
    await page.screenshot({path: path.join(__dirname, 'screenshots/03_excel_matrices.png'), fullPage: true});
    await page.getByRole('button', {name: 'Пример с новым пользователем', exact: true}).click();
    await settle();
    await calculate.click();
    await settle();
    await page.getByRole('tab', {name: 'Ход расчёта', exact: true}).click();
    await page.getByRole('combobox', {name: 'Пара для подробного расчёта', exact: true}).click();
    await page.getByRole('option', {name: 'U5 / P3 · новый пользователь', exact: true}).click();
    await page.getByText('Рекомендуем P3: средний рейтинг 5.000.', {exact: true}).waitFor();
    await settle();
    await page.screenshot({path: path.join(__dirname, 'screenshots/04_cold_start.png'), fullPage: true});
    if (await page.locator('[data-testid="stException"]').count()) throw new Error('Streamlit exception');
    console.log('Saved 4 screenshots; Excel formula, matrices and cold start verified.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
