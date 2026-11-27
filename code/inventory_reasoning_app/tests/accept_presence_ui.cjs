/* Real local SAM + MobileCLIP and simulated-backend UI test; no remote calls. */
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

(async () => {
  const root = path.resolve(__dirname, '../../..');
  const out = path.join(root, 'outputs', 'presence_mode_check');
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({headless: true,
    executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe', args: ['--disable-gpu']});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 900}});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto('http://127.0.0.1:7865/', {waitUntil: 'domcontentloaded'});
    await page.waitForFunction(() => document.querySelector('#outputDir').value !== '', null, {timeout: 45000});
    assert.equal(await page.locator('#recognitionMode').inputValue(), 'classify');
    assert.equal(await page.locator('#runQwen').isVisible(), true);
    await page.selectOption('#recognitionMode', 'presence');
    assert.equal(await page.locator('#runPresence').isVisible(), true);
    assert.equal(await page.locator('#runQwen').isVisible(), false);
    assert.equal(await page.locator('#mobileclipSettings').isVisible(), true);
    assert.equal(await page.locator('#mobileclipFusionSettings').isVisible(), false);
    await page.locator('#inventoryLocation').fill('2.1.1');
    await page.locator('#loadMockInventory').click();
    await page.waitForFunction(() => document.querySelector('#mockInventoryJson').value.includes('吊装带'));
    const data = JSON.parse(await page.locator('#mockInventoryJson').inputValue());
    assert.equal(data.location, '2.1.1');
    assert.equal(data.items.length, 6);
    assert.deepEqual(data.items.map(x => x.name), ['吊装带', '滑轮', '卸扣', '护绳环', '绞盘绳', '双钩棘轮紧线器/卡线器']);
    await page.locator('#loadImage').click();
    await page.waitForFunction(() => document.querySelector('#imageInfo').textContent.includes('1601'));
    await page.locator('summary').filter({hasText:'高级分割参数'}).click();
    await page.locator('#samLongSide').fill('768');
    await page.locator('summary').filter({hasText:'高级分割参数'}).click();
    console.log('Running real SAM on 2.1.1 at long side 768...', Date.now());
    await page.locator('#runSam').click();
    await page.waitForFunction(() => /SAM 完成|SAM 运行失败/.test(document.querySelector('#runStatus').textContent), null, {timeout: 240000});
    const samStatus = await page.locator('#runStatus').innerText();
    assert.match(samStatus, /SAM 完成/);
    const checkboxes = page.locator('#candidateList input[type=checkbox]');
    const count = await checkboxes.count();
    assert.ok(count > 0, 'SAM needs at least one candidate');
    for (let i = 0; i < count; i++) await checkboxes.nth(i).uncheck();
    console.log(`SAM kept ${count} candidates; all unchecked before inventory matching.`);
    console.log('Running real MobileCLIP matching...', Date.now());
    await page.locator('#runPresence').click();
    await page.waitForFunction(() => /模拟清单匹配完成|清单匹配失败/.test(document.querySelector('#runStatus').textContent), null, {timeout: 240000});
    const matchStatus = await page.locator('#runStatus').innerText();
    assert.match(matchStatus, /模拟清单匹配完成/);
    const rows = await page.locator('#presenceTable tbody tr').allTextContents();
    assert.equal(rows.length, 6);
    assert.equal(await page.locator('#presenceTable tbody img').count(), 6);
    assert.ok(rows.every(row => row.includes('最相似 #')));
    assert.match(await page.locator('#presenceSummary').innerText(), /已与表格中的库位 2.1.1 原图核验一致/);
    assert.ok(rows.some(row => row.includes('待复核') || row.includes('未检出')));
    await page.locator('#presenceResultSection').scrollIntoViewIfNeeded();
    await page.locator('#presenceResultSection').screenshot({path:path.join(out,'results.png')});
    const detail = {samStatus, candidateCount:count, matchStatus,
      summary:await page.locator('#presenceSummary').innerText(), rows};
    fs.writeFileSync(path.join(out, 'browser_results.json'), JSON.stringify(detail, null, 2));
    console.log(JSON.stringify(detail, null, 2));
    await page.selectOption('#recognitionMode', 'classify');
    assert.equal(await page.locator('#runQwen').isVisible(), true);
    assert.equal(await page.locator('#runPresence').isVisible(), false);
    await page.selectOption('#recognitionMode', 'presence');
    assert.equal(await page.locator('#presenceTable tbody tr').count(), 6);
    await page.locator('#inventoryLocation').fill('2.1.2');
    await page.locator('#loadMockInventory').click();
    await page.waitForFunction(() => document.querySelector('#mockInventoryJson').value.includes('2.1.2'));
    await page.locator('#runPresence').click();
    await page.waitForFunction(() => document.querySelector('#runStatus').textContent.includes('清单匹配失败'));
    assert.match(await page.locator('#runStatus').innerText(), /不一致/);
    assert.deepEqual(errors, []);
    console.log('PASS: real UI, mock list, all crops despite unchecked boxes, mode restoration, wrong-location guard.');
  } finally {
    await browser.close();
  }
})().catch(err => {console.error(err); process.exitCode=1;});
