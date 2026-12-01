//! Private dispatcher probe; production io.rs copied unmodified into private crate.
use std::sync::{Arc,atomic::{AtomicUsize,Ordering}};
use std::time::{Duration,Instant};
mod models {
    pub type Record=std::collections::HashMap<String,String>;
    #[derive(Clone,Copy,Debug)] pub enum Side { A, B }
}
mod io;
use io::*;
struct Slow { produced:Arc<AtomicUsize>, consumed:usize, calls:usize }
impl BatchSink for Slow {
    fn name(&self)->&str {"slow"}
    fn subscriptions(&self)->Vec<Dataset>{vec![Dataset::Unmatched]}
    fn begin(&mut self,_:&[Dataset])->Result<(),String>{Ok(())}
    fn write_batch(&mut self,rows:BatchRows<'_>)->Result<(),String>{
        let BatchRows::Unmatched(rows)=rows else {panic!("wrong rows")};
        assert!(rows.len()<=512);
        let before=self.produced.load(Ordering::SeqCst);
        assert_eq!(before-self.consumed,rows.len(),"no read-ahead batches");
        std::thread::sleep(Duration::from_millis(2));
        assert_eq!(before,self.produced.load(Ordering::SeqCst),"producer advanced while sink blocked");
        self.consumed+=rows.len();self.calls+=1;Ok(())
    }
    fn finish(&mut self)->Result<(),String>{assert_eq!(self.consumed,131072);Ok(())}
    fn abort(&mut self)->Result<(),String>{Err("unexpected abort".into())}
}
fn main()->Result<(),Box<dyn std::error::Error>>{
    let produced=Arc::new(AtomicUsize::new(0));
    let mut sink=Slow{produced:produced.clone(),consumed:0,calls:0};
    let start=Instant::now();
    {let mut sinks:[&mut dyn BatchSink;1]=[&mut sink];
    let mut dispatch=Dispatcher::new(&mut sinks,false)?;
    dispatch.deliver(|d|{
        for n in 0..256 {
            let rows:Vec<_>=(0..512).map(|i|UnmatchedRow{side:models::Side::B,id:format!("{}",n*512+i),best_id:None,best_score:None}).collect();
            produced.fetch_add(rows.len(),Ordering::SeqCst);
            d.write(BatchRows::Unmatched(&rows))?;
        } Ok(())
    })?;}
    assert_eq!(sink.calls,256);
    println!("PASS rows={} calls={} max_in_flight_rows=512 sleep_ms=2 wall_seconds={:.6}",sink.consumed,sink.calls,start.elapsed().as_secs_f64());Ok(())
}
