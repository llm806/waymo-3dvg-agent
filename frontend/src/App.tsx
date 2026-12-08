import { localeTag, setLocale, t, useLocale } from './shared/locale.ts'
import { lazy, Suspense, useEffect, useState } from 'react'
import './App.css'
import './workspace.css'
import BatchWorkspace from './features/tasks/BatchWorkspace'
import { currentView, openResult, pages } from './navigation'

const TaskSamples = lazy(() => import('./features/results/TaskSamples'))
const ResearchWorkspace = lazy(() => import('./features/research/ResearchWorkspace'))
const brand = 'Waymo 3DVG Agent'

export default function App() {
  const locale = useLocale()
  const [view, setView] = useState(currentView)
  const [location,setLocation]=useState(window.location.hash)
  const blindReview=view==='research'&&new URLSearchParams(location.split('?')[1]).has('review')
  useEffect(() => { document.documentElement.lang = localeTag() }, [locale])
  useEffect(() => {
    const change = () => { setView(currentView()); setLocation(window.location.hash); window.scrollTo(0, 0) }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  return <div className="research-app">
    <header className="research-header">
      <div className="workspace-container research-header-inner">
        {blindReview?<span className="research-brand">{brand}</span>:<a className="research-brand" href="#annotate">{brand}</a>}
        {!blindReview&&<nav className="research-navigation" aria-label={t("主导航")}>{pages.map(p => <a key={p.id} href={'#' + p.id} aria-current={view === p.id ? 'page' : undefined}>{t(p.title)}</a>)}</nav>}
        <button className="language-toggle" type="button" lang={locale === 'zh' ? 'en' : 'zh-CN'} onClick={() => setLocale(locale === 'zh' ? 'en' : 'zh')}>{locale === 'zh' ? 'English' : '中文'}</button>
      </div>
    </header>
    <main className="workspace-container">
      <header className="research-title">
        <h1>{blindReview?t("独立人工盲审"):t(pages.find(p => p.id === view)!.title)}</h1>
      </header>
      {!blindReview&&<div hidden={view !== 'annotate'}><BatchWorkspace active={view === 'annotate'} onOpenPacket={openResult} /></div>}
      <Suspense fallback={<div className="panel results-loading" role="status"><span className="loading-dot"/>{t("正在加载…")}</div>}>
        {view === 'results' && <TaskSamples />}
        {view === 'research' && <ResearchWorkspace key={location} />}
      </Suspense>
    </main>
  </div>
}
