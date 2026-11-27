const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',args:['--disable-gpu']});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:900}}), errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto('http://127.0.0.1:7866/',{waitUntil:'domcontentloaded'});
    await page.selectOption('#recognitionMode','photo_change');
    await page.waitForFunction(()=>document.querySelector('#changeLocation').options.length===28);
    await page.waitForFunction(()=>Array.from(document.querySelectorAll('#changeHistory option')).some(x=>x.textContent.includes('发现疑似变化')));
    const id=await page.locator('#changeHistory option').filter({hasText:'发现疑似变化'}).first().getAttribute('value');
    await page.selectOption('#changeHistory',id); await page.locator('#openChangeHistory').click();
    await page.waitForFunction(()=>document.querySelector('#changeSummary').textContent.includes('发现疑似变化'));
    assert.ok((await page.locator('#changeDetails').innerText()).includes('疑似变化'));
    await page.waitForFunction(()=>{const i=document.querySelector('#changeAnnotation');return i.complete && i.naturalWidth>0});
    assert.equal(await page.locator('#changeAnnotation').isVisible(),true);
    assert.equal(await page.locator('#changeConfirm').isChecked(),false);
    await page.locator('#photoChangeResultSection').screenshot({path:path.resolve(__dirname,'../../../outputs/photo_change_acceptance/browser_changed_history.png')});
    const bad=await page.locator('#changeHistory option').filter({hasText:'无法可靠比较'}).first().getAttribute('value');
    await page.selectOption('#changeHistory',bad); await page.locator('#openChangeHistory').click();
    await page.waitForFunction(()=>document.querySelector('#changeSummary').textContent.includes('无法可靠比较'));
    assert.equal(await page.locator('#changeAnnotation').isVisible(),false);
    assert.deepEqual(errors,[]); console.log('PASS: changed and unreliable history, annotation, no automatic baseline');
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
