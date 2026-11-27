/* Browser smoke test: UI mode switches only; no model calls or saved settings. */
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

(async () => {
  const root = path.resolve(__dirname, '../../..');
  const out = path.join(root, 'outputs', 'classifier_ui_check');
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({
    headless: true,
    executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    args: ['--disable-gpu']
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    const pageErrors = [];
    page.on('pageerror', error => pageErrors.push(error.message));
    let savedPayload = null;
    let endToEndPayload = null;
    const classificationPayloads = [];
    await page.route('**/api/catalog/current', route => route.fulfill({ json: {
      loaded: true, names: [], specs_by_name: {}, counts: { items: 0, unique_names: 0 }, preview: []
    } }));
    await page.route('**/api/classify', async route => {
      classificationPayloads.push(route.request().postDataJSON().config);
      await route.fulfill({ json: { rows: [], names: [], specs_by_name: {}, seconds: 0 } });
    });
    await page.route('**/api/config', async route => {
      if (route.request().method() !== 'POST') return route.continue();
      savedPayload = route.request().postDataJSON().config;
      const { siliconflow_api_key, ...safeConfig } = savedPayload;
      await route.fulfill({ json: { config: { ...safeConfig, siliconflow_api_key_configured: true } } });
    });
    await page.route('**/api/qwen/end_to_end', async route => {
      endToEndPayload = route.request().postDataJSON().config;
      await route.fulfill({ json: { rows: [], detections: [], names: [], specs_by_name: {}, seconds: 0 } });
    });
    await page.goto('http://127.0.0.1:7860/', { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => document.querySelector('#outputDir').value !== '', null, { timeout: 30000 });
    await page.selectOption('#classifierType', 'qwen');
    assert.equal(await page.locator('#mobileclipSettings').isVisible(), false);
    assert.equal(await page.locator('#qwenSettings').evaluate(e => e.open), true);
    await page.selectOption('#qwenBackend', 'transformers');
    assert.equal(await page.locator('#qwenLocalSettings').isVisible(), true);
    assert.equal(await page.locator('#qwenApiSettings').isVisible(), false);
    await page.locator('summary').filter({ hasText: '高级分割参数' }).click();
    await page.locator('#minArea').fill('0.0015');
    await page.locator('summary').filter({ hasText: '高级分割参数' }).click();
    await page.selectOption('#qwenModelPreset', 'custom');
    await page.locator('#qwenDir').fill('models/qwen/test-local');
    await page.selectOption('#qwenBackend', 'siliconflow');
    assert.equal(await page.locator('#qwenLocalSettings').isVisible(), false);
    assert.equal(await page.locator('#qwenApiSettings').isVisible(), true);
    await page.locator('#siliconflowModel').fill('test-model');
    await page.locator('#siliconflowApiKey').fill('test-dummy-key');
    await page.locator('#classifierType').scrollIntoViewIfNeeded();
    await page.screenshot({ path: path.join(out, 'qwen-api.png') });

    await page.selectOption('#classifierType', 'mobileclip2');
    assert.equal(await page.locator('#mobileclipSettings').isVisible(), true);
    assert.equal(await page.locator('#qwenSettings').evaluate(e => e.open), false);
    assert.equal(await page.locator('#qwenApiSettings').isVisible(), false);
    await page.locator('#mobileclipDir').fill('models/mobileclip2/test');
    await page.locator('#mobileclipAlpha').fill('0.65');
    await page.locator('#classifierType').scrollIntoViewIfNeeded();
    await page.screenshot({ path: path.join(out, 'mobileclip.png') });
    await page.selectOption('#classifierType', 'qwen');
    assert.equal(await page.locator('#siliconflowApiKey').inputValue(), 'test-dummy-key');
    assert.equal(await page.locator('#qwenDir').inputValue(), 'models/qwen/test-local');
    await page.selectOption('#classifierType', 'mobileclip2');
    assert.equal(await page.locator('#mobileclipAlpha').inputValue(), '0.65');
    assert.equal(await page.locator('#mobileclipDir').inputValue(), 'models/mobileclip2/test');
    assert.equal(await page.locator('#minArea').inputValue(), '0.0015');
    await page.locator('#qwenSettings summary').click();
    assert.equal(await page.locator('#qwenApiSettings').isVisible(), true);
    assert.match(await page.locator('#qwenUsageNote').innerText(), /端到端/);

    await page.locator('#runEndToEnd').click();
    await page.waitForFunction(() => document.querySelector('#runStatus').textContent.includes('端到端识别完成'));
    assert.equal(endToEndPayload.classifier_type, 'mobileclip2');
    assert.equal(endToEndPayload.qwen_backend, 'siliconflow');
    assert.equal(endToEndPayload.siliconflow_api_key, 'test-dummy-key');
    await page.locator('#runQwen').click();
    await page.waitForFunction(() => document.querySelector('#runStatus').textContent.includes('分类完成'));
    assert.equal(classificationPayloads[0].classifier_type, 'mobileclip2');
    await page.selectOption('#classifierType', 'qwen');
    await Promise.all([
      page.waitForResponse(response => response.url().endsWith('/api/classify')),
      page.locator('#runQwen').click()
    ]);
    await page.waitForFunction(() => document.querySelector('#runStatus').textContent.includes('分类完成'));
    assert.equal(classificationPayloads[1].classifier_type, 'qwen');
    await page.selectOption('#classifierType', 'mobileclip2');
    await page.locator('#saveConfig').click();
    await page.waitForFunction(() => document.querySelector('#runStatus').textContent === '配置已保存');
    assert.equal(savedPayload.classifier_type, 'mobileclip2');
    assert.equal(savedPayload.mobileclip_alpha, 0.65);
    assert.equal(savedPayload.min_area_ratio, 0.0015);
    assert.equal(savedPayload.mobileclip_model_dir, 'models/mobileclip2/test');
    assert.equal(savedPayload.qwen_model_dir, 'models/qwen/test-local');
    assert.equal(savedPayload.qwen_backend, 'siliconflow');
    assert.equal(savedPayload.siliconflow_api_key, 'test-dummy-key');
    await page.setViewportSize({ width: 700, height: 900 });
    const widthCheck = await page.evaluate(() => ({ width: innerWidth, scroll: document.documentElement.scrollWidth,
      overflow: [...document.querySelectorAll('body *')].filter(e => e.getBoundingClientRect().right > innerWidth + 1)
        .slice(0, 8).map(e => ({ tag: e.tagName, id: e.id, cls: e.className, right: Math.round(e.getBoundingClientRect().right) })) }));
    assert.equal(widthCheck.scroll <= widthCheck.width, true, JSON.stringify(widthCheck));
    assert.deepEqual(pageErrors, []);
    console.log('PASS: classifier visibility, backend visibility, preserved values, simulated end-to-end and save payload');
    console.log(`Screenshots: ${out}`);
  } finally {
    await browser.close();
  }
})().catch(err => { console.error(err); process.exitCode = 1; });
