const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');

(async () => {
  const root=path.resolve(__dirname,'../../..');
  const out=path.join(root,'outputs','photo_change_acceptance'); fs.mkdirSync(out,{recursive:true});
  const browser=await chromium.launch({headless:true, executablePath:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',args:['--disable-gpu']});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:900}});
    const errors=[]; page.on('pageerror',e=>errors.push(e.message));
    await page.goto('http://127.0.0.1:7866/',{waitUntil:'domcontentloaded'});
    await page.waitForFunction(()=>document.querySelector('#outputDir').value !== '',null,{timeout:45000});
    await page.selectOption('#recognitionMode','photo_change');
    await page.waitForFunction(()=>document.querySelector('#changeLocation').options.length === 28);
    assert.equal(await page.locator('#runQwen').isVisible(),false);
    await page.selectOption('#changeLocation','2.1.1');
    const original=path.join(root,'test','2.1.1.png');
    await page.locator('#changeBefore').setInputFiles(original);
    await page.locator('#changeAfter').setInputFiles(original);
    await page.locator('#changeConfirm').check();
    await page.locator('summary').filter({hasText:'高级分割参数'}).click();
    await page.locator('#samLongSide').fill('768');
    console.log('Running identical photo pair with real models, SAM long side 768');
    await page.locator('#runPhotoChange').click();
    await page.waitForFunction(()=>!document.querySelector('#runPhotoChange').disabled,null,{timeout:600000});
    const same=await page.locator('#changeSummary').innerText(); console.log('same:',same);
    const sameOption=await page.locator('#changeHistory option').last().getAttribute('value');
    assert.ok(sameOption); await page.selectOption('#changeHistory',sameOption);
    await page.locator('#openChangeHistory').click();
    await page.waitForFunction(() => document.querySelector('#changeBefore').value === '');
    assert.equal(await page.locator('#changeBefore').inputValue(),'');
    assert.equal(await page.locator('#changeConfirm').isChecked(),false);
    await page.locator('#photoChangeResultSection').scrollIntoViewIfNeeded();
    await page.locator('#photoChangeResultSection').screenshot({path:path.join(out,'browser_history.png')});
    await page.selectOption('#recognitionMode','presence'); assert.equal(await page.locator('#runPresence').isVisible(),true);
    await page.selectOption('#recognitionMode','classify'); assert.equal(await page.locator('#runQwen').isVisible(),true);
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(out,'browser_result.json'),JSON.stringify({same,record:sameOption,errors},null,2));
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
