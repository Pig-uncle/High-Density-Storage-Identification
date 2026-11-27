const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
(async()=>{
  const root=path.resolve(__dirname,'../../..');
  const out=path.join(root,'outputs/entity_compare_acceptance_final_20261111');
  const input=path.join(root,'outputs/photo_change_runs/20261111_163232_a8caab00c5d5');
  const browser=await chromium.launch({headless:true,executablePath:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',args:['--disable-gpu']});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto('http://127.0.0.1:7866/',{waitUntil:'domcontentloaded'});
    await page.selectOption('#recognitionMode','photo_change');
    await page.waitForFunction(()=>document.querySelector('#changeLocation').options.length===56);
    await page.selectOption('#changeLocation','2.2.1');
    for(const [side,file] of [['Before','before.original'],['After','after.original']])
      await page.locator('#change'+side).setInputFiles({name:side+'.png',mimeType:'image/png',buffer:fs.readFileSync(path.join(input,file))});
    await page.locator('#changeConfirm').check();
    await page.locator('summary').filter({hasText:'高级分割参数'}).click();
    await page.locator('#samLongSide').fill('768');
    let latest;
    for(let i=0;i<2;i++){
      const response=page.waitForResponse(r=>r.url().endsWith('/api/photo-change/compare'),{timeout:600000});
      await page.locator('#runPhotoChange').click();
      const res=await response;latest=await res.json();
      assert.equal(res.status(),200);assert.equal(latest.pipeline_version,'sam_entity_batch_v1');
      assert.notEqual(latest.status,'unreliable');assert.equal(latest.reference_cache.hit,Boolean(i));
      assert.ok(latest.changes.every(c=>c.source==='sam_instance'));
      assert.ok(latest.candidates.before.length && latest.candidates.after.length);
      assert.ok(latest.candidates.after[0].crop_url && latest.candidates.after[0].mask_url);
      await page.waitForFunction(id=>Array.from(document.querySelector('#changeHistory').options).some(o=>o.value===id),latest.id);
      await page.waitForFunction(()=>!document.querySelector('#runPhotoChange').disabled);
    }
    assert.match(await page.locator('#changeDetails').innerText(),/缓存：命中/);
    assert.match(await page.locator('#changeLegend').innerText(),/SAM 掩码轮廓/);
    await page.selectOption('#changeHistory',latest.id);await page.locator('#openChangeHistory').click();
    await page.waitForFunction(()=>document.querySelector('#changeBefore').value==='');
    assert.match(await page.locator('#changeDetails').innerText(),/缓存：命中/);
    await page.locator('#photoChangeResultSection').screenshot({path:path.join(out,'ui_2.2.1.png')});
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({id:latest.id,status:latest.status,alerts:latest.changes.length,cache:latest.reference_cache.hit,seconds:latest.seconds},null,2));
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
