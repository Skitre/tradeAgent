import i18n from '../i18n';
import type { NotificationItem, TradeNotifType } from '../types';

/** 交易类通知：每条都是独立事件，不合并 */
export interface TradeNotification {
  kind: 'trade';
  key: string;
  type: TradeNotifType;
  symbol: string | null;
  side: 'LONG' | 'SHORT' | null;
  quantity: number | null;
  price: number | null;
  pnl: number | null;
  latestAt: string;
  unread: boolean;
}

export type MergedNotification = TradeNotification;

const isTrade = (type: number): type is TradeNotifType => type >= 3 && type <= 6;

/**
 * 过滤并整理交易通知（逐仓强平 / 止损 / 止盈 / 全仓爆仓），每条独立展示并按时间倒序。
 */
export function mergeNotifications(list: NotificationItem[]): MergedNotification[] {
  const groups = new Map<string, TradeNotification>();

  for (const n of list) {
    if (!isTrade(n.type)) continue;
    groups.set(`${n.type}:${n.id}`, {
      kind: 'trade',
      key: `${n.type}:${n.id}`,
      type: n.type,
      symbol: n.symbol,
      side: n.side,
      quantity: n.quantity,
      price: n.price,
      pnl: n.pnl,
      latestAt: n.createdAt,
      unread: !n.isRead,
    });
  }

  return [...groups.values()].sort((a, b) => b.latestAt.localeCompare(a.latestAt));
}

/**
 * 方向与事件的词表 key。存 key 不存文案：这是模块级常量，
 * 直接存 i18n.t(...) 的结果会在模块加载那一刻定死，切语言不跟着变。
 */
const SIDE_KEY: Record<'LONG' | 'SHORT', string> = {
  LONG: 'account:notif.side.long',
  SHORT: 'account:notif.side.short',
};
const TRADE_KEY: Record<Exclude<TradeNotifType, 6>, string> = {
  3: 'account:notif.trade.liquidation',
  4: 'account:notif.trade.stopLoss',
  5: 'account:notif.trade.takeProfit',
};

/** 交易类标题：`BTCUSDT 多单强平` / `全仓爆仓 · 3 个仓位` */
export function describeTrade(g: TradeNotification): string {
  if (g.type === 6) {
    // quantity 在全仓爆仓下是"爆掉的仓位数"，不是币的数量
    const count = g.quantity == null ? null : Math.round(g.quantity);
    return count
      ? i18n.t('account:notif.trade.crossCount', { count })
      : i18n.t('account:notif.trade.cross');
  }
  const side = g.side ? i18n.t(SIDE_KEY[g.side]) : '';
  // symbol/side 缺一个就会在句子里留个空档，统一压掉，免得出现双空格或行首空格
  return i18n.t(TRADE_KEY[g.type], { symbol: g.symbol ?? '', side }).replace(/\s{2,}/g, ' ').trim();
}
