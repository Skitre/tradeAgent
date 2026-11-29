import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { useEffect, lazy, Suspense } from 'react';
import { Loader2 } from 'lucide-react';
import { Layout } from './components/Layout';
import { Home } from './pages/Home';
import { BStockList } from './pages/BStockList';
import { BStockRoute } from './pages/BStockDetail';
import { Portfolio } from './pages/Portfolio';
import { PositionHistory } from './pages/PositionHistory';
import { Ledger } from './pages/Ledger';
import { Trades } from './pages/Trades';
import { CoinRoute } from './pages/Coin';
import { CoinSelect } from './pages/CoinSelect';
import { CommoditySelect } from './pages/CommoditySelect';
import { TradFiSelect } from './pages/TradFiSelect';
import { Markets } from './pages/Markets';
import { Admin } from './pages/Admin';
import { Me } from './pages/Me';
import { Prediction } from './pages/Prediction';
import { AiAgent } from './pages/AiAgent';
import { Arena } from './pages/Arena';
import { ArenaDetail } from './pages/ArenaDetail';
import { MyTrader, MyTraderHome, MyTraderRoute } from './pages/MyTrader';
import { Strategies } from './pages/Strategies';
import { Backtest } from './pages/Backtest';
import { TestnetMonitor } from './pages/TestnetMonitor';
import { ForceOrders } from './pages/ForceOrders';
import { EconCalendar } from './pages/EconCalendar';
import { useUserStore } from './stores/userStore';

// 指令生成器单独成 chunk，主包不为它涨
const PromptGen = lazy(() => import('./pages/PromptGen').then(m => ({ default: m.PromptGen })));
const pageLoading = (
  <div className="flex justify-center p-8"><Loader2 className="w-5 h-5 animate-spin text-muted-foreground" /></div>
);

declare global {
  interface Window {
    /** 开屏动画的收尾钩子，定义在 index.html 内联脚本里（那边还有 6s 兜底，漏调不会卡死） */
    __wiibSplashDone?: () => void;
  }
}

function App() {
  const fetchUser = useUserStore(s => s.fetchUser);

  // 本地单用户模式：挂载即拉取本地默认账户（id=1），拉不到时退避重试
  useEffect(() => {
    let alive = true;
    let busy = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let delay = 2000;
    const stuck = () => !useUserStore.getState().user;
    const load = async () => {
      busy = true;
      await fetchUser();
      busy = false;
      if (!alive || !stuck()) return;
      timer = setTimeout(() => { if (stuck()) void load(); }, delay);
      delay = Math.min(delay * 2, 30_000);
    };
    // 开屏只等头一次
    void load().finally(() => window.__wiibSplashDone?.());
    const onOnline = () => {
      if (busy || !stuck()) return;
      clearTimeout(timer);
      void load();
    };
    window.addEventListener('online', onOnline);
    return () => {
      alive = false;
      clearTimeout(timer);
      window.removeEventListener('online', onOnline);
    };
  }, [fetchUser]);

  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<Home />} />
          {/* 四个市场列表共用一层页签，切市场时那一层不重挂 */}
          <Route element={<Markets />}>
            <Route path="/bstock" element={<BStockList />} />
            <Route path="/coin" element={<CoinSelect />} />
            <Route path="/commodity" element={<CommoditySelect />} />
            <Route path="/tradfi" element={<TradFiSelect />} />
          </Route>
          <Route path="/bstock/:symbol" element={<BStockRoute />} />
          <Route path="/trades" element={<Trades />} />
          <Route path="/coin/:symbol" element={<CoinRoute />} />
          <Route path="/arena" element={<Arena />} />
          <Route path="/arena/:id" element={<ArenaDetail />} />
          <Route path="/force-orders" element={<ForceOrders />} />
          <Route path="/calendar" element={<EconCalendar />} />
          <Route path="/portfolio" element={<Portfolio />} />
          <Route path="/portfolio/history" element={<PositionHistory />} />
          <Route path="/ledger" element={<Ledger />} />
          <Route path="/admin" element={<Admin />} />
          <Route path="/me" element={<Me />} />
          <Route path="/prediction" element={<Prediction />} />
          <Route path="/ai" element={<AiAgent />} />
          {/* /my-trader 跳到名下第一个，一个都没有跳新建 */}
          <Route path="/my-trader" element={<MyTraderHome />} />
          <Route path="/my-trader/new" element={<MyTrader traderId={null} />} />
          <Route path="/my-trader/:id" element={<MyTraderRoute />} />
          <Route path="/prompt-gen" element={<Suspense fallback={pageLoading}><PromptGen /></Suspense>} />
          <Route path="/strategies" element={<Strategies />} />
          <Route path="/backtest" element={<Backtest />} />
          <Route path="/testnet" element={<TestnetMonitor />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}

export default App;
