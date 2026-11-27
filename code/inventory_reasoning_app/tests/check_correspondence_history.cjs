const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
(async()=>{
  const root=path.resolve(__dirname,'../../..');
  const out=path.join(root,'outputs/photo_correspondence_acceptance_20261111');
  const browser=await chromium.launch({headless:true,executablePath:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',args:['--disable-gpu']});
  try{
    const page=await browser.newPage({viewport:{width:1600,height:1000}}),errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto('http://127.0.0.1:7867/',{waitUntil:'domcontentloaded'});
    await page.selectOption('#recognitionMode','photo_change');
    await page.waitForFunction(()=>document.querySelector('#changeLocation').options.length===56);
    await page.selectOption('#changeLocation','6.2.3');
    await page.waitForFunction(()=>document.querySelector('#changeHistory').options.length>1);
    await page.locator('#changeHistory').selectOption({index:1});
    await page.locator('#openChangeHistory').click();
    await page.waitForFunction(()=>!document.querySelector('#changeCorrespondence').hidden &&
      document.querySelector('#correspondBefore').naturalWidth>0 && document.querySelector('#correspondAfter').naturalWidth>0);
    assert.match(await page.locator('#correspondBeforeLink').getAttribute('href'),/correspond_before/);
    assert.match(await page.locator('#correspondAfterLink').getAttribute('href'),/correspond_after/);
    await page.locator('#changeCorrespondence summary').click();
    assert.ok(await page.locator('#changePairList img').count()>=2);
    await page.locator('#correspondBefore').evaluate(img=>img.decode());
    await page.locator('#correspondAfter').evaluate(img=>img.decode());
    await page.locator('#changePairList img').first().evaluate(img=>img.decode());
    const box=await page.locator('#correspondBefore').boundingBox();
    assert.ok(box.width>200 && box.height>100);
    await page.locator('#changeCorrespondence').screenshot({path:path.join(out,'correspondence_ui_final.png')});
    assert.deepEqual(errors,[]);
    console.log('OK: history, full-size links, corresponding candidate thumbnails');
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
