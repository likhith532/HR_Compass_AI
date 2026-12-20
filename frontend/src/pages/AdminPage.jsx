import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import { AlertTriangle, LockKeyhole } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import Sidebar from '../components/Sidebar'
import AdminPanel from '../components/AdminPanel'
import { getAdminToken, setAdminToken, verifyAdminToken } from '../services/api'
import './AdminPage.css'

export default function AdminPage({ role, setRole }) {
  const navigate = useNavigate()
  const [token, setToken] = useState('')
  const [authorized, setAuthorized] = useState(false)
  const [checking, setChecking] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    const existingToken = getAdminToken()
    if (!existingToken) {
      setChecking(false)
      return
    }
    verifyAdminToken(existingToken)
      .then(() => setAuthorized(true))
      .catch(() => setAdminToken(''))
      .finally(() => setChecking(false))
  }, [])

  const handleLogin = async (event) => {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      await verifyAdminToken(token)
      setAdminToken(token)
      setAuthorized(true)
      setToken('')
    } catch (err) {
      setAdminToken('')
      setError(err?.response?.data?.error || 'Admin authentication failed.')
    } finally {
      setBusy(false)
    }
  }

  const handleLogout = () => {
    setAdminToken('')
    setAuthorized(false)
  }

  return (
    <div className="admin-page" id="admin-page">
      <Sidebar role={role} setRole={setRole} chatCount={0} helpfulCount={0} onClearChat={() => {}} />
      <div className="admin-content">
        {role !== 'HR' ? (
          <motion.div className="access-denied" initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
            <div className="access-denied-icon"><AlertTriangle size={32} /></div>
            <h2>Access Restricted</h2>
            <p>Select the HR workspace to continue, then authenticate with the server-side admin token.</p>
            <button className="access-denied-btn" onClick={() => navigate('/')}>Back to Chat</button>
          </motion.div>
        ) : checking ? (
          <div className="access-denied" role="status">Checking administrator session…</div>
        ) : authorized ? (
          <>
            <div style={{ display: 'flex', justifyContent: 'flex-end', padding: '12px 24px' }}>
              <button className="access-denied-btn" onClick={handleLogout}>Lock Admin Panel</button>
            </div>
            <AdminPanel />
          </>
        ) : (
          <form className="access-denied" onSubmit={handleLogin}>
            <div className="access-denied-icon"><LockKeyhole size={32} /></div>
            <h2>HR administrator sign-in</h2>
            <p>Enter the private admin token configured on the server. The workspace role selector alone does not grant administrative access.</p>
            <label htmlFor="admin-token">Admin token</label>
            <input id="admin-token" type="password" autoComplete="current-password" value={token} onChange={(e) => setToken(e.target.value)} required style={{ width: 'min(360px, 90%)', padding: '12px', borderRadius: '8px' }} />
            {error && <p role="alert">{error}</p>}
            <button className="access-denied-btn" type="submit" disabled={busy || !token}>{busy ? 'Verifying…' : 'Unlock Admin Panel'}</button>
          </form>
        )}
      </div>
    </div>
  )
}
