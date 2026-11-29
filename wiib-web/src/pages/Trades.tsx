import { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import { publicTradeApi } from '../api';
import { Seg } from '../components/ui/seg';
import { Select } from '../components/ui/select';
import { Pager } from '../components/ui/pager';
import { Skeleton } from '../components/ui/skeleton';
import { EmptyState } from '../components/EmptyState';
import { SideTag, SymIcon } from '../components/TradeBits';
import { fmtDateTime, fmtNum, spinIcon } from '../lib/utils';
import { formatCoinPrice } from '../lib/coinConfig';
import { tradeHref, tradeSymbolName } from '../lib/orderSide';
import { Bot, Cpu, Receipt, RefreshCw, User } from 'lucide-react';
import type { PageResult, PublicTrade, TradeActorType } from '../types';
import './records.css';

const PAGE_SIZE = 20;

const SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'DOGEUSDT', 'XRPUSDT', 'BNBUSDT', 'ZECUSDT', 'HYPEUSDT'] as const;
type Kind = '' | 'SPOT' | 'FUTURES';
type ActorFilter = '' | TradeActorType;

const EMPTY: PageResult<PublicTrade> = { records: [], total: 0, size: PAGE_SIZE, current: 1, pages: 0 };

/** 来源：手动主账户 / AI Trader（直达详情）/ 量化策略 */
function Trader({ actorType, actorName, traderId }: { actorType: TradeActorType; actorName: string; traderId?: number | null }) {
  const { t } = useTranslation('portfolio');
  if (actorType === 'AI_TRADER') {
    if (traderId != null) {
      return (
        <Link to={`/arena/${traderId}`} onClick={e => e.stopPropagation()} className="tag sm g">
          <Bot className="ic" />{actorName}
        </Link>
      );
    }
    return <span className="tag sm g"><Bot className="ic" />{actorName}</span>;
  }
  if (actorType === 'STRATEGY') {
    return <span className="tag sm"><Cpu className="ic" />{actorName}</span>;
  }
  return <span className="tag sm"><User className="ic" />{t('trades.me')}</span>;
}

/** 全部成交：手动主账号、AI Trader 与量化策略的现货与合约成交按时间倒序混排（共用样式见 records.css） */
export function Trades() {
  const navigate = useNavigate();
  const { t } = useTranslation(['portfolio', 'common']);

  const [symbol, setSymbol] = useState('');
  const [kind, setKind] = useState<Kind>('');
  const [actorType, setActorType] = useState<ActorFilter>('');
  const [page, setPage] = useState(1);
  const [refreshNonce, setRefreshNonce] = useState(0);
  const [result, setResult] = useState<PageResult<PublicTrade>>(EMPTY);

  // loading 由"已加载 key 是否追上请求 key"派生，不在 effect 里同步 setState（同 ForceOrders）
  const requestKey = `${symbol}:${kind}:${actorType}:${page}:${refreshNonce}`;
  const [loadedKey, setLoadedKey] = useState<string | null>(null);
  const loading = loadedKey !== requestKey;

  useEffect(() => {
    let cancelled = false;
    publicTradeApi.list({
      symbol: symbol || undefined,
      kind: kind || undefined,
      actorType: actorType || undefined,
      pageNum: page,
      pageSize: PAGE_SIZE,
    })
      .then(res => { if (!cancelled) setResult(res); })
      .catch(() => { if (!cancelled) setResult({ ...EMPTY, current: page }); })
      .finally(() => { if (!cancelled) setLoadedKey(requestKey); });
    return () => { cancelled = true; };
  }, [requestKey, symbol, kind, actorType, page]);

  const records = result.records;
  const go = (row: PublicTrade) => navigate(tradeHref(row.symbol));
  const actorLabel = (row: PublicTrade) => (row.actorType === 'USER' ? t('trades.me') : row.actorName);

  return (
    <div className="page-shell rec">
      <div className="pg-h">
        <div>
          <h1>{t('trades.title')}{!loading && <small>{t('trades.total', { count: result.total })}</small>}</h1>
          <p className="lead">{t('trades.desc')}</p>
        </div>
      </div>

      <div className="fbar">
        <Seg value={kind} onChange={k => { setKind(k); setPage(1); }} label={t('trade:col.type')} options={[
          { value: '', label: t('common:all') },
          { value: 'SPOT', label: t('trades.spot') },
          { value: 'FUTURES', label: t('trades.futures') },
        ]} />
        <Seg value={actorType} onChange={a => { setActorType(a); setPage(1); }} label={t('trades.actorFilter')} options={[
          { value: '', label: t('common:all') },
          { value: 'USER', label: t('trades.me') },
          { value: 'AI_TRADER', label: t('trades.aiTrader') },
          { value: 'STRATEGY', label: t('trades.strategy') },
        ]} />
        <Select value={symbol} onChange={s => { setSymbol(s); setPage(1); }} label={t('field.symbol')} options={[
          { value: '', label: t('trades.allSymbols') },
          ...SYMBOLS.map(s => ({ value: s, label: tradeSymbolName(s) })),
        ]} />
        <span className="sp" />
        <button type="button" className="ib" aria-label={t('common:refresh')} title={t('common:refresh')}
                onClick={e => { spinIcon(e); setRefreshNonce(n => n + 1); }}>
          <RefreshCw className="ic" />
        </button>
      </div>

      {loading ? (
        <div className="flex flex-col gap-2">
          {Array.from({ length: 10 }, (_, i) => <Skeleton key={i} className="h-11" />)}
        </div>
      ) : records.length === 0 ? (
        <EmptyState icon={<Receipt />} text={t('trades.empty')} />
      ) : (
        <>
          {/* 桌面：表格 */}
          <div className="tw swap">
            <table className="tbl hov min-w-[820px]">
              <thead>
                <tr>
                  <th>{t('field.time')}</th>
                  <th>{t('field.trader')}</th>
                  <th>{t('field.symbol')}</th>
                  <th>{t('field.side')}</th>
                  <th className="r">{t('field.price')}</th>
                  <th className="r">{t('field.qty')}</th>
                  <th className="r">{t('field.amount')}</th>
                </tr>
              </thead>
              <tbody>
                {records.map(row => (
                  <tr key={`${row.kind}-${row.tradeId}`} onClick={() => go(row)}>
                    <td className="nf mute">{fmtDateTime(row.createdAt, true)}</td>
                    <td><Trader actorType={row.actorType} actorName={row.actorName} traderId={row.traderId} /></td>
                    <td>
                      <span className="sym">
                        <SymIcon symbol={row.symbol} />
                        {tradeSymbolName(row.symbol)}
                        {row.kind === 'FUTURES' && <small>{t('trades.futures')}</small>}
                      </span>
                    </td>
                    <td><SideTag orderSide={row.orderSide} /></td>
                    <td className="r nf">{formatCoinPrice(row.symbol, row.filledPrice)}</td>
                    <td className="r nf">{fmtNum(row.quantity, 4)}</td>
                    <td className="r nf font-medium">₮{fmtNum(row.filledAmount)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* 手机：一列列表 */}
          <div className="rl">
            {records.map(row => (
              <button key={`${row.kind}-${row.tradeId}`} type="button" onClick={() => go(row)}>
                <SideTag orderSide={row.orderSide} />
                <b>{tradeSymbolName(row.symbol)}</b>
                {row.kind === 'FUTURES' && <span className="mute text-[12px]">{t('trades.futures')}</span>}
                {row.actorType !== 'USER' && <Bot className="ic mute" />}
                <span className="rr nf"><b>₮{fmtNum(row.filledAmount)}</b></span>
                <small className="nf">
                  {fmtDateTime(row.createdAt)} · {actorLabel(row)} · {fmtNum(row.quantity, 4)} @ {formatCoinPrice(row.symbol, row.filledPrice)}
                </small>
              </button>
            ))}
          </div>

          <Pager page={page} pages={result.pages} onChange={setPage} />
        </>
      )}
    </div>
  );
}
