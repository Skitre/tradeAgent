import { useState, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { Link } from 'react-router-dom';
import { useUserStore } from '../stores/userStore';
import { useTheme } from '../hooks/useTheme';
import { Switch } from '../components/ui/switch';
import { NotificationList } from '../components/NotificationList';
import { LanguageSettingRow } from '../components/LanguageSwitcher';
import { ResetAccountDialog } from '../components/ResetAccountDialog';
import { Avatar } from '../components/Avatar';
import { useNotificationPanel } from '../hooks/useNotificationPanel';
import {
  Bell, ChevronRight, FlaskConical, History, Layers, Megaphone,
  RotateCcw, Swords, Wallet,
} from 'lucide-react';
import { useReleaseStore } from '../stores/releaseStore';
import { LATEST_VERSION } from '../lib/releases';
import { cn, fmtNum, fmtSignedPct } from '../lib/utils';
import './Me.css';

export function Me() {
  const { t } = useTranslation(['account', 'common']);
  const { user, fetchUser } = useUserStore();
  const { toggleTheme, isDark } = useTheme();
  const [resetOpen, setResetOpen] = useState(false);
  const openNotes = useReleaseStore(s => s.openNotes);

  // 通知：手机端顶栏铃铛是 hidden lg:flex 看不到，这里是手机用户唯一的通知入口。
  // 订阅与开合逻辑跟顶栏铃铛共用一份 hook，未读数也是同一份
  const userId = user?.id ?? null;
  const {
    unread, open: notifOpen, loading: notifLoading, items: notifItems, toggle: toggleNotif,
  } = useNotificationPanel(userId);

  // user 没到之前先不渲染
  if (!user) return null;

  // 一行入口的里子：图标、名字、右边去向箭头
  const rowBody = (icon: ReactNode, label: string) => (
    <>
      {icon}{label}
      <span className="go2"><ChevronRight className="ic" /></span>
    </>
  );

  return (
    <div className="page-shell">
      <div className="p-me">
        <div className="who">
          <Avatar name={user.username} src={user.avatar} />
          <div className="min-w-0">
            <b className="truncate">{user.username}</b>
            <span className="nf">ID: {user.id}</span>
          </div>
          <div className="as">
            <b className="nf">₮{fmtNum(user.totalAssets)}</b>
            <span className={cn('nf', user.profitPct >= 0 ? 'up' : 'dn')}>{fmtSignedPct(user.profitPct)}</span>
          </div>
        </div>

        {/* 通知（手机端唯一入口；PC 顶栏也有铃铛，两处共用同一份列表组件），点开就地展开 */}
        <div className="blk grp">
          <button type="button" className="row" aria-expanded={notifOpen} onClick={() => void toggleNotif()}>
            <Bell className="ic" />{t('notif.title')}
            <span className="go2">
              {unread > 0 && <em className="nf">{unread > 99 ? '99+' : unread}</em>}
              <ChevronRight className="ic" />
            </span>
          </button>
          <div className={cn('col', notifOpen && 'open')}>
            <div>
              <div className="nl">
                <NotificationList
                  items={notifItems}
                  loading={notifLoading}
                  className="max-h-80"
                />
              </div>
            </div>
          </div>
        </div>

        {/* 各处入口：手机底栏只有 5 格，其余页面从这里进 */}
        <div className="blk grp">
          {/* 账单没进顶栏/底栏（导航已经满了），另一个入口在持仓页仓位历史旁边 */}
          <Link className="row" to="/ledger">{rowBody(<Wallet className="ic" />, t('me.nav.ledger'))}</Link>
          <Link className="row" to="/portfolio/history">{rowBody(<History className="ic" />, t('me.nav.history'))}</Link>
          <Link className="row" to="/arena">{rowBody(<Swords className="ic" />, t('me.nav.arena'))}</Link>
          <Link className="row" to="/strategies">{rowBody(<Layers className="ic" />, t('me.nav.strategies'))}</Link>
          <Link className="row" to="/backtest">{rowBody(<FlaskConical className="ic" />, t('me.nav.backtest'))}</Link>
          {/* 更新日志：点开更新弹窗，右边带当前版本号 */}
          <button type="button" className="row" onClick={openNotes}>
            <Megaphone className="ic" />{t('me.nav.releases')}
            <span className="go2"><span className="nf">v{LATEST_VERSION}</span><ChevronRight className="ic" /></span>
          </button>
        </div>

        {/* 设置：语言、深色模式，即点即存 */}
        <div className="blk set">
          <LanguageSettingRow />
          <div className="sw-row">
            <div><b>{t('me.themeDark')}</b></div>
            <Switch checked={isDark} onChange={toggleTheme} label={t('me.themeDark')} />
          </div>
        </div>

        <div className="blk set rst">
          <div>
            <b>{t('me.reset.title')}</b>
            <p>{t('me.reset.desc')}</p>
            <button type="button" className="btn risk" onClick={() => setResetOpen(true)}>
              <RotateCcw className="ic" />{t('me.reset.action')}
            </button>
          </div>
        </div>
      </div>

      <ResetAccountDialog open={resetOpen} onClose={() => setResetOpen(false)} onDone={() => void fetchUser()} />
    </div>
  );
}
