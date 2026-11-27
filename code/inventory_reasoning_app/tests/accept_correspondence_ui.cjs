const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
(async()=>{
  const root=path.resolve(__dirname,'../../..');
  const out=path.join(root,'outputs/photo_correspondence_acceptance_20261111');
  const input=path.join(root,'outputs/photo_change_runs/20261111_172710_ad21035fc47a');
  const browser=await chromium.launch({headless:true,executablePath:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',args:['--disable-gpu']});
  try {
    const page=await browser.newPage({viewport:{width:1600,height:1000}}), errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto('http://127.0.0.1:7867/',{waitUntil:'domcontentloaded'});
    await page.selectOption('#recognitionMode','photo_change');
    await page.waitForFunction(()=>document.querySelector('#changeLocation').options.length===56);
    await page.selectOption('#changeLocation','6.2.3');
    for(const [side,file] of [['Before','before.original'],['After','after.original']])
      await page.locator('#change'+side).setInputFiles({name:side+'.png',mimeType:'image/png',buffer:fs.readFileSync(path.join(input,file))});
    await page.locator('#changeConfirm').check();
    const response=page.waitForResponse(r=>r.url().endsWith('/api/photo-change/compare'),{timeout:600000});
    await page.locator('#runPhotoChange').click();
    const res=await response, data=await res.json();
    assert.equal(res.status(),200);assert.equal(data.location,'6.2.3');assert.notEqual(data.status,'unreliable');
    assert.ok(data.urls.correspond_before && data.urls.correspond_after);
    assert.ok(data.correspondence_pairs.length>0);
    const prior=new Set(),next=new Set();
    for(const [i,p] of data.correspondence_pairs.entries()){
      assert.equal(p.label,'P'+String(i+1).padStart(2,'0'));
      assert.match(p.color,/^#[0-9a-f]{6}$/);
      assert.ok(!prior.has(p.before_id) && !next.has(p.after_id));
      prior.add(p.before_id);next.add(p.after_id);
      assert.ok(!data.uncertainties.some(u=>(u.before_ids||[]).includes(p.before_id)||(u.after_ids||[]).includes(p.after_id)));
    }
    await page.waitForFunction(()=>!document.querySelector('#changeCorrespondence').hidden &&
      document.querySelector('#correspondBefore').naturalWidth>0 && document.querySelector('#correspondAfter').naturalWidth>0);
    await page.waitForFunction(id=>Array.from(document.querySelector('#changeHistory').options).some(o=>o.value===id),data.id);
    await page.locator('#changeCorrespondence summary').click();
    assert.match(await page.locator('#changePairList').innerText(),/P01/);
    await page.locator('#changeCorrespondence').screenshot({path:path.join(out,'correspondence_ui.png')});
    await page.selectOption('#changeHistory',data.id);await page.locator('#openChangeHistory').click();
    await page.waitForFunction(()=>document.querySelector('#changeBefore').value==='');
    assert.equal(await page.locator('#changeCorrespondence').isVisible(),true);
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({id:data.id,status:data.status,alerts:data.changes.length,
      pairs:data.correspondence_pairs.length,uncertainties:data.uncertainties.length,seconds:data.seconds},null,2));
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
