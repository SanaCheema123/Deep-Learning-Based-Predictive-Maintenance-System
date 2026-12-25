import{LoaderCircle,RefreshCw,AlertCircle,Activity,Database,BrainCircuit,Clock3}from'lucide-react';import type{ReactNode}from'react';
export function Loading({label='Loading data'}:{label?:string}){return <div className="state"><LoaderCircle className="spin" size={22}/><span>{label}</span></div>}
export function ErrorBox({message,retry}:{message:string;retry?:()=>void}){return <div className="error-box"><AlertCircle size={19}/><span>{message}</span>{retry&&<button className="button subtle" onClick={retry}><RefreshCw size={15}/> Retry</button>}</div>}
export function Empty({title,detail}:{title:string;detail:string}){return <div className="empty"><Activity size={28}/><strong>{title}</strong><span>{detail}</span></div>}
export function PageTitle({eyebrow,title,description,action}:{eyebrow:string;title:string;description:string;action?:ReactNode}){return <div className="page-title"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{action}</div>}
export function Stat({label,value,icon:Icon,sub}:{label:string;value:string|number;icon:typeof Activity;sub?:string}){return <div className="stat"><div className="stat-icon"><Icon size={18}/></div><div><span className="stat-label">{label}</span><strong>{value}</strong>{sub&&<small>{sub}</small>}</div></div>}
export function fmt(value:unknown,digits=1){const n=Number(value);return Number.isFinite(n)?n.toFixed(digits):'—'}
export const statIcons={activity:Activity,data:Database,model:BrainCircuit,time:Clock3};
