import { useEffect, useState } from 'react'

/**
 * Manages Tailwind class-based dark mode in memory (initialized from OS preference).
 * Does not persist anything to localStorage.
 */
export function useDarkMode() {
  const [dark, setDark] = useState<boolean>(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return false
    return window.matchMedia('(prefers-color-scheme: dark)').matches
  })

  useEffect(() => {
    const root = document.documentElement
    if (dark) {
      root.classList.add('dark')
    } else {
      root.classList.remove('dark')
    }
  }, [dark])

  return {
    dark,
    toggle: () => setDark((prev) => !prev),
  }
}
