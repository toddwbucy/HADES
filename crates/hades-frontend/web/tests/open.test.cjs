/* The script of the reply to the one-time link (g9 step 2). */
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const source=fs.readFileSync(require('node:path').join(__dirname,'../open.js'),'utf8');
const key='a'.repeat(64);
function run({setItem,meta={content:key}}={}){
 const calls=[],status={textContent:''};
 vm.runInNewContext(source,{
   document:{querySelector:q=>q==='meta[name="hades-page-key"]'?meta:null,
     getElementById:id=>id==='status'?status:null},
   localStorage:{setItem:setItem||((name,value)=>calls.push(['store',name,value]))},
   location:{replace:to=>calls.push(['replace',to])}});
 return {calls,status};
}
test('the key is stored before the page moves on',()=>{
 const {calls,status}=run();
 assert.deepEqual(calls,[['store','hades.viewer.pageKey',key],['replace','/']]);
 assert.equal(status.textContent,'');
});
test('a page that cannot keep the key says so and stays',()=>{
 for(const fault of [{setItem:()=>{throw Error('QuotaExceededError')}},{meta:null}]){
  const {calls,status}=run(fault);
  assert.deepEqual(calls,[]);
  assert.match(status.textContent,/did not store its page key/);
 }
});
