const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
(async()=>{
  const root=path.resolve(__dirname,'../../..');
  const browser=await chromium.launch({headless:true,executablePath:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',args:['--disable-gpu']});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto('http://127.0.0.1:7867/',{waitUntil:'domcontentloaded'});
    await page.selectOption('#recognitionMode','photo_change');
    await page.waitForFunction(()=>document.querySelector('#changeLocation').options.length===56);
    assert.equal(await page.locator('#changeContinue').isChecked(),true);
    await page.selectOption('#changeLocation','6.2.3');
    const id='20261111_195919_d5bbb4eb4be9';
    const actual=await (await page.request.get('http://127.0.0.1:7867/api/photo-change/history/'+id)).json();
    assert.equal(actual.status,'unreliable');assert.equal(actual.comparison_reliable,false);
    assert.ok(actual.candidate_counts.before && actual.candidate_counts.after && actual.timings.mobileclip);
    assert.ok(actual.quality_warnings.length);
    await page.route('**/api/photo-change/compare',async route=>{
      const body=route.request().postDataBuffer().toString('utf8');
      assert.match(body,/"continue_on_unreliable":true/);
      await route.fulfill({status:200,contentType:'application/json',body:JSON.stringify(actual)});
    });
    await page.locator('#changeBefore').setInputFiles(path.join(root,'test/2026-11-10_相机/6.2.3.png'));
    await page.locator('#changeAfter').setInputFiles(path.join(root,'test/2026-11-11_相机/6.2.3.png'));
    await page.locator('#changeConfirm').check();
    await page.locator('#runPhotoChange').click();
    await page.waitForFunction(()=>document.querySelector('#changeDetails').textContent.includes('配准未通过'));
    assert.match(await page.locator('#changeSummary').innerText(),/仅供人工参考/);
    assert.match(await page.locator('#changeDetails').innerText(),/不能据此确认增减或无变化/);
    assert.match(await page.locator('#correspondAfterTitle').innerText(),/未核验/);
    assert.equal(await page.locator('#changeCorrespondence').isVisible(),true);
    await page.locator('#correspondBefore').evaluate(img=>img.decode());
    await page.locator('#correspondAfter').evaluate(img=>img.decode());
    await page.locator('#photoChangeResultSection').screenshot({path:path.join(root,'outputs/nov11_photo_relaxed_acceptance/ui.png')});
    assert.deepEqual(errors,[]);
    console.log('OK: default continuation, warning and uncertain alignment UI');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
