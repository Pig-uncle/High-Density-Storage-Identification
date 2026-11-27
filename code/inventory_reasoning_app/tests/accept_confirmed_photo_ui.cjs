/* Run on disposable 7866 service. The source image stays local. */
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
(async () => {
  const root = path.resolve(__dirname, '../../..');
  const browser = await chromium.launch({ headless: true, executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe', args: ['--disable-gpu'] });
  try {
    const page = await browser.newPage({viewport:{width:1440,height:900}}), errors=[];
    page.on('pageerror', e=>errors.push(e.message));
    await page.goto('http://127.0.0.1:7866/', {waitUntil:'domcontentloaded'});
    await page.selectOption('#recognitionMode','photo_change');
    await page.waitForFunction(()=>document.querySelector('#changeLocation').options.length===56);
    for (const location of ['6.2.2','8.2.1','8.2.2','8.2.3','8.2.4']) {
      await page.selectOption('#changeLocation', location);
      assert.equal(await page.locator('#runPhotoChange').isDisabled(), false);
      assert.match(await page.locator('#changeLocationNotice').innerText(), /截断/);
    }
    const file = path.join(root,'outputs/latest_workbook_audit/test_8.2.4.png');
    await page.locator('#changeBefore').setInputFiles(file);
    await page.locator('#changeAfter').setInputFiles(file);
    await page.locator('#changeConfirm').check();
    await page.locator('summary').filter({hasText:'高级分割参数'}).click();
    await page.locator('#samLongSide').fill('768');
    const response = page.waitForResponse(r=>r.url().endsWith('/api/photo-change/compare'),{timeout:600000});
    await page.locator('#runPhotoChange').click();
    const r=await response, data=await r.json();
    assert.equal(r.status(),200);
    assert.equal(data.location,'8.2.4');
    assert.match(data.reference_warning,/截断/);
    assert.ok(['no_observed_change','changes','unreliable'].includes(data.status));
    if (data.status==='no_observed_change') assert.match(data.message,/可见区域/);
    await page.waitForFunction(()=>document.querySelector('#changeDetails').textContent.includes('截断'));
    await page.waitForFunction(id=>Array.from(document.querySelector('#changeHistory').options).some(o=>o.value===id),data.id);
    await page.selectOption('#changeHistory', data.id);
    await page.locator('#openChangeHistory').click();
    await page.waitForFunction(()=>document.querySelector('#changeBefore').value==='');
    assert.match(await page.locator('#changeDetails').innerText(),/截断/);
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({location:data.location,status:data.status,message:data.message,reference_warning:data.reference_warning,reference:data.reference,candidate_counts:data.candidate_counts,record:data.id},null,2));
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
