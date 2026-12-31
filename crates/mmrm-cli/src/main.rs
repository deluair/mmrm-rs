use mmrm_core::*;
use std::{collections::BTreeMap, io::BufRead};
fn numbers(s: &str) -> std::result::Result<Vec<f64>, std::num::ParseFloatError> {
    s.split(',').map(str::parse).collect()
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let lines = std::io::stdin().lock().lines();
    match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice(){
["fit",cov,method,times,c]=>{
let cov=match *cov{"un"=>Covariance::Un,"ar1"=>Covariance::Ar1,"arh1"=>Covariance::Arh1,"cs"=>Covariance::Cs,"toep"=>Covariance::Toep,"sp"=>Covariance::SpatialPower,_=>return Err("invalid covariance".into())};
let method=match *method{"ml"=>Method::Ml,"reml"=>Method::Reml,_=>return Err("invalid method".into())};
let c=numbers(c)?;let mut data=BTreeMap::new();
for line in lines{let line=line?;let mut fields=line.split(',');let id=fields.next().ok_or("missing id")?;let s=data.entry(id.to_string()).or_insert_with(||Subject{visits:vec![],y:vec![],x:vec![]});
s.visits.push(fields.next().ok_or("missing visit")?.parse()?);s.y.push(fields.next().ok_or("missing y")?.parse()?);
let x=fields.map(str::parse).collect::<std::result::Result<Vec<f64>,_>>()?;if x.len()!=c.len(){return Err("design width must match contrast".into())}s.x.extend(x)}
let f=fit(&data.into_values().collect::<Vec<_>>(),&numbers(times)?,cov,method)?;
let e=f.contrast(&c,false)?;
println!("ll={}\nbeta={:?}\ntheta={:?}\ncov={:?}\nestimate={}\nvariance={}\ndf={}",f.log_likelihood,f.beta,f.theta,f.covariance,e.value,e.variance,e.df);
if method==Method::Reml{println!("kr_variance={}",f.contrast(&c,true)?.variance)}
},
["mi",strategy,draws,seed,burn,thin]=>{
let strategy=match *strategy{"j2r"=>Strategy::JumpToReference,"cr"=>Strategy::CopyReference,"cir"=>Strategy::CopyIncrements,"mar"=>Strategy::Mar,_=>return Err("invalid strategy".into())};
let mut p=vec![];for line in lines{let line=line?;let mut f=line.split(',');
let treated=match f.next(){Some("0")=>false,Some("1")=>true,_=>return Err("expected arm 0/1".into())};
p.push(Patient{treated,baseline:f.next().ok_or("baseline")?.parse()?,event:f.next().ok_or("event")?.parse()?,y:f.map(|v|if v=="NA"{Ok(None)}else{v.parse().map(Some)}).collect::<std::result::Result<_,_>>()?})}
let e=impute(&p,strategy,Chain{seed:seed.parse()?,burn:burn.parse()?,thin:thin.parse()?,draws:draws.parse()?},|y|ancova(&p,&y.chunks(p[0].y.len()).map(|r|r[r.len()-1]).collect::<Vec<_>>()))?;
let a=pool(&e)?;println!("estimate={}\nvariance={}\ndf={}",a.value,a.variance,a.df)
},
_=>return Err("usage: mmrm fit COV METHOD TIMES CONTRAST | mmrm mi STRATEGY DRAWS SEED BURN THIN (CSV on stdin)".into())}
    Ok(())
}
