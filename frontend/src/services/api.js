import axios from 'axios'

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || '/api',
  timeout: 120000,
})

api.interceptors.request.use((config) => {
  const token = sessionStorage.getItem('hrcompass_admin_token')
  if (token && config.url?.startsWith('/admin/')) config.headers.Authorization = `Bearer ${token}`
  return config
})

export const getAdminToken = () => sessionStorage.getItem('hrcompass_admin_token') || ''
export const setAdminToken = (token) => {
  if (token) sessionStorage.setItem('hrcompass_admin_token', token)
  else sessionStorage.removeItem('hrcompass_admin_token')
}
export const getHealth = () => api.get('/health')
export const getRoles = () => api.get('/roles')
export const getIndexStatus = () => api.get('/index-status')
export const sendChat = (query, role) => api.post('/chat', { query, role })
export const verifyAdminToken = (token) => api.post('/admin/session', { token })
export const getDocuments = () => api.get('/admin/documents')
export const uploadDocuments = (files) => {
  const form = new FormData()
  files.forEach((file) => form.append('files', file))
  return api.post('/admin/upload', form)
}
export const deleteDocument = (filename) =>
  api.delete(`/admin/document/${encodeURIComponent(filename)}`)
export const rebuildIndex = () => api.post('/admin/rebuild')
export default api
