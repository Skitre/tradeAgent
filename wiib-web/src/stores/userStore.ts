import { create } from 'zustand';
import type { User } from '../types';
import { authApi } from '../api';

interface UserState {
  user: User | null;
  loading: boolean;
  setUser: (user: User | null) => void;
  fetchUser: () => Promise<void>;
}

export const useUserStore = create<UserState>()((set) => ({
  user: null,
  loading: false,

  setUser: (user: User | null) => set({ user }),

  fetchUser: async () => {
    try {
      set({ loading: true });
      const user = await authApi.current();
      set({ user });
    } catch {
      // 5xx/超时/断网是一时的，交由外层退避重试
    } finally {
      set({ loading: false });
    }
  },
}));
