import { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ArrowUpRight, Bot, Database, Eye, LayoutGrid, Library, Pickaxe, Ruler, SquareFunction, TriangleAlert } from 'lucide-react';
import { alpha, type DataStatus } from './api';
import { usePoll } from './poll';
import { AuthErrorContext, useFail } from './toast';
import { Header } from './components/Header';
import { Splash } from './components/Splash';
import { Badge } from './components/ui';
import { DataPanel } from './pages/DataPanel';
import { MinePanel } from './pages/MinePanel';
import { ObservationPanel } from './pages/ObservationPanel';
import { BoardPanel } from './pages/BoardPanel';
import { LibraryPanel } from './pages/LibraryPanel';
import { ReferencePanel } from './pages/ReferencePanel';
import { EvalPanel } from './pages/EvalPanel';
import { TraderPanel } from './pages/TraderPanel';

// 交易员是首页，放第一个；其余按流程排：数据 → 挖掘 → 观察区 → 因子库 → 看板，工具放最后
const TABS = [
  { id: 'trader', icon: Bot },
  { id: 'data', icon: Database },
  { id: 'mine', icon: Pickaxe },
  { id: 'observe', icon: Eye },
  { id: 'library', icon: Library },
  { id: 'board', icon: LayoutGrid },
  { id: 'reference', icon: Ruler },
  { id: 'eval', icon: SquareFunction },
] as const;

type Tab = (typeof TABS)[number]['id'];

/** 当前分区记在地址的 # 上，刷新页还在原处；没带 # 是首页（交易员） */
const tabFromHash = (): Tab => TABS.find(t => `#${t.id}` === location.hash)?.id ?? 'trader';

export function App() {
  const { t } = useTranslation();
  const fail = useFail();
  // 本地单用户模式：直接作为管理员进入
  const admin = true;
  const [status, setStatus] = useState<DataStatus | null>(null);
  // 头一次拉状态失败的原因，显示在开屏上；拉到过之后的失败只弹提示
  const [down, setDown] = useState<string | null>(null);
  const connected = useRef(false);
  const [tab, setTab] = useState<Tab>(tabFromHash);
  const shown: Tab = tab;

  const onAuthError = useCallback(() => {}, []);

  const loadStatus = useCallback(() => alpha.dataStatus()
    .then(s => { connected.current = true; setStatus(s); setDown(null); })
    .catch((err: Error) => { if (connected.current) fail(err); else setDown(err.message); }), [fail]);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  // 刷新数据或补算参照网格跑着的时候每 3 秒看一眼进度
  const refreshing = (status?.refresh.running || status?.pool.grid.running) ?? false;
  usePoll(refreshing, loadStatus, 3000);

  const go = (id: Tab) => {
    setTab(id);
    history.replaceState(null, '', `#${id}`);
  };

  const items = TABS.map(({ id, icon }) => ({ id, icon, label: t(`tabs.${id}`) }));

  return (
    <AuthErrorContext.Provider value={onAuthError}>
      <Splash ready={status !== null} error={down} onRetry={() => void loadStatus()} />
      {status && (
        <div className="flex min-h-screen flex-col">
          <Header items={items} active={shown} onGo={go} admin={admin} badges={<>
            {refreshing && <Badge tone="info" pulse>{t('data.refreshing')}</Badge>}
            {!status.loaded && <Badge tone="warn" icon={TriangleAlert}>{t('data.none')}</Badge>}
          </>} />

          {/* 各块都常驻，切走只是藏起来：挖掘那块的事件流不断 */}
          <main className="wrap flex-1">
            <div className="pg-h"><h1>{t('title')}</h1></div>
            <div className="mt-10">
              <div hidden={shown !== 'trader'}>
                <TraderPanel active={shown === 'trader'} admin={admin} />
              </div>
              <div hidden={shown !== 'data'}>
                <DataPanel status={status} active={shown === 'data'} admin={admin} onReload={loadStatus} />
              </div>
              <div hidden={shown !== 'mine'}>
                <MinePanel active={shown === 'mine'} />
              </div>
              <div hidden={shown !== 'observe'}><ObservationPanel active={shown === 'observe'} /></div>
              <div hidden={shown !== 'library'}><LibraryPanel active={shown === 'library'} loaded={status.loaded} /></div>
              <div hidden={shown !== 'board'}>
                <BoardPanel active={shown === 'board'} admin={admin} />
              </div>
              <div hidden={shown !== 'reference'}><ReferencePanel active={shown === 'reference'} admin={admin} /></div>
              <div hidden={shown !== 'eval'}><EvalPanel loaded={status.loaded} /></div>
            </div>
          </main>

          <footer className="wrap foot">
            <span className="font-medium text-fg">{t('footer.brand')}</span>
            <nav className="flex flex-wrap gap-x-5 gap-y-1">
              <a href="/" className="transition-colors hover:text-fg">WhatIfIBought</a>
              <a href="https://github.com/mamawai/wtfibought" target="_blank" rel="noopener noreferrer"
                 className="inline-flex items-center gap-0.5 transition-colors hover:text-fg">
                GitHub<ArrowUpRight className="w-3 h-3" />
              </a>
            </nav>
            <span>{t('footer.disclaimer')}</span>
          </footer>
        </div>
      )}
    </AuthErrorContext.Provider>
  );
}
