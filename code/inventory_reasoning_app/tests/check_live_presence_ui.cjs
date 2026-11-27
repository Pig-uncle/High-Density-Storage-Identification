/* Read-only smoke test against the running WebUI; no model or config writes. */
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');

(async () => {
  const browser = await chromium.launch({headless:true,
    executablePath:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe', args:['--disable-gpu']});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:900}});
    const errors=[];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto('http://127.0.0.1:7860/', {waitUntil:'domcontentloaded'});
    await page.waitForFunction(() => document.querySelector('#outputDir').value !== '', null, {timeout:45000});
    await page.selectOption('#recognitionMode', 'presence');
    await page.locator('#inventoryLocation').fill('2.1.1');
    await page.locator('#loadMockInventory').click();
    await page.waitForFunction(() => document.querySelector('#mockInventoryJson').value.includes('吊装带'));
    const inventory = JSON.parse(await page.locator('#mockInventoryJson').inputValue());
    assert.equal(inventory.location, '2.1.1');
    assert.equal(inventory.items.length, 6);
    assert.equal(await page.locator('#runPresence').isVisible(), true);
    assert.equal(await page.locator('#runQwen').isVisible(), false);
    assert.equal(await page.locator('#presenceResultSection').isVisible(), true);
    await page.locator('#inventoryModeSettings').scrollIntoViewIfNeeded();
    await page.screenshot({path:path.resolve(__dirname,'../../../outputs/presence_mode_check/live_ui.png')});
    let requested;
    await page.route('**/api/mock-inventory/match', async route => {
      requested = route.request().postDataJSON();
      await route.fulfill({json:{location:'2.1.1', candidate_count:2, excluded_candidates:0, threshold:0.25,
        provenance:{verified:true, message:'测试库位'}, seconds:0, items:[
          {name:'吊装带',spec:'8T',status:'candidate_found',best_similarity:0.3,evidence_candidate_number:1,
           evidence_crop_url:'/api/catalog/photo/E2',shared_best_candidate:true},
          {name:'滑轮',spec:null,status:'not_detected',best_similarity:0.2,evidence_candidate_number:1,
           evidence_crop_url:'/api/catalog/photo/E2',shared_best_candidate:true}
        ]}});
    });
    await page.locator('#runPresence').click();
    await page.waitForFunction(() => document.querySelector('#runStatus').textContent.includes('模拟清单匹配完成'));
    assert.equal(requested.inventory.items.length, 6);
    assert.equal(await page.locator('#presenceTable tbody tr').count(), 2);
    assert.match(await page.locator('#presenceTable').innerText(), /未达阈值/);
    assert.equal(await page.locator('#presenceTable .warn').count(), 2);
    await page.selectOption('#recognitionMode', 'classify');
    assert.equal(await page.locator('#runQwen').isVisible(), true);
    assert.deepEqual(errors, []);
    console.log('PASS: live WebUI mock inventory, mode switch, six local items');
  } finally { await browser.close(); }
})().catch(e => {console.error(e); process.exitCode=1;});
