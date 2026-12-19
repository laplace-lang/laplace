//! The .lapis syntax tree. Every node that can be the subject of an
//! error carries the [`Span`] (line and column) where it starts.

use std::fmt;

/// 1-based line and column in the source file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

/// Doc comments from the file header (`//@laplace`, `//@brief`, `//@param`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Docs {
    pub laplace: bool,
    pub brief: Option<String>,
    pub params: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KernelFile {
    pub docs: Docs,
    pub name: String,
    pub span: Span,
    pub tuning: Vec<Decl>,
    pub state: Vec<Decl>,
    pub init: Option<Block>,
    pub functions: Vec<FunDef>,
    /// `None` only if the file has no `step` block (a check error).
    pub step: Option<Block>,
    /// Sections in source order, for duplicate/ordering errors.
    pub sections: Vec<(Section, Span)>,
    /// `false` for a file of shared functions only (A5): no kernel, and
    /// `name`, `span` and the sections are empty.
    pub has_kernel: bool,
    /// This file's top-level `functions { }` (A5), shared with every
    /// kernel in its package. Each has `origin` set to this file.
    pub shared: Vec<FunDef>,
    /// `kernel name uses population { ... }` (extensions C2, E7).
    pub uses_population: bool,
    /// `kernel name : jax uses batches { ... }` (JAX step 9).
    pub uses_batches: bool,
    /// `kernel name : jax { ... }` (JAX step 1): the word after the colon
    /// and where it is written. The checker accepts only `jax`.
    pub backend: Option<(String, Span)>,
    /// `: jax(float32)`: the word in parentheses and where it is written.
    pub backend_option: Option<(String, Span)>,
    /// S2: the file's `library { import ... }`, in source order.
    pub imports: Vec<Import>,
}

/// S2: `import name` or `import name@1.2.0` in a `.lapis` file's
/// `library { }`. `pkg::f(...)` calls in the file name these packages.
#[derive(Clone, Debug, PartialEq)]
pub struct Import {
    pub name: String,
    /// `@1.2.0`: an assertion that the lock pins exactly this (S5).
    pub version: Option<String>,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    Tuning,
    State,
    Init,
    Functions,
    Step,
}

impl Section {
    pub fn name(self) -> &'static str {
        match self {
            Section::Tuning => "tuning",
            Section::State => "state",
            Section::Init => "init",
            Section::Functions => "functions",
            Section::Step => "step",
        }
    }
}

/// A declared type. Sizes are `None` in function signatures (unsized, as
/// in Stan) and `Some` in declarations.
#[derive(Clone, Debug, PartialEq)]
pub enum TypeExpr {
    Void,
    Int,
    Real,
    Vector(Option<Box<Expr>>),
    Matrix(Option<(Box<Expr>, Box<Expr>)>),
    Tuple(Vec<TypeExpr>),
    /// `array[] T` (E4): growable, one index. Bounds on a declaration
    /// apply to every element. The expression is the declared capacity,
    /// `array[<= N] T` (JAX step 0): always `None` in a function signature.
    Array(Box<TypeExpr>, Option<Box<Expr>>),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bounds {
    pub lower: Option<Expr>,
    pub upper: Option<Expr>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdaptTag {
    /// `step_size` or `metric` (checked in 2.2).
    pub name: String,
    pub args: Vec<(String, Expr)>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decl {
    pub ty: TypeExpr,
    pub bounds: Bounds,
    pub name: String,
    pub init: Option<Expr>,
    pub adapt: Option<AdaptTag>,
    /// `@warmup` (E4): where it is written.
    pub warmup: Option<Span>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FunDef {
    pub ret: TypeExpr,
    pub name: String,
    pub params: Vec<(TypeExpr, String)>,
    pub body: Block,
    pub span: Span,
    /// A5: the file a package-level shared function is defined in (its
    /// `span` is in that file); `None` for a kernel's own function.
    pub origin: Option<String>,
    /// S3: written `pub`. Only a package-level shared function may be; a
    /// package exports exactly its `pub` functions.
    pub public: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LValue {
    pub name: String,
    pub index: Vec<Expr>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DestructTarget {
    /// `(real a, ...)`: declares a new variable.
    Declare(TypeExpr, String, Span),
    /// `(a, ...)`: assigns an existing one.
    Existing(String, Span),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Decl(Decl),
    Assign {
        target: LValue,
        op: AssignOp,
        value: Expr,
        span: Span,
    },
    Destructure {
        targets: Vec<DestructTarget>,
        value: Expr,
        span: Span,
    },
    If {
        cond: Expr,
        then: Box<Stmt>,
        els: Option<Box<Stmt>>,
        span: Span,
    },
    For {
        var: String,
        lo: Expr,
        hi: Expr,
        body: Box<Stmt>,
        span: Span,
    },
    While {
        cond: Expr,
        body: Box<Stmt>,
        span: Span,
    },
    Return(Option<Expr>, Span),
    /// `break;`: leaves the innermost enclosing loop.
    Break(Span),
    /// `continue;`: starts the next iteration of the innermost enclosing loop.
    Continue(Span),
    Block(Block),
    Expr(Expr),
}

impl Stmt {
    pub fn span(&self) -> Span {
        match self {
            Stmt::Decl(d) => d.span,
            Stmt::Assign { span, .. }
            | Stmt::Destructure { span, .. }
            | Stmt::If { span, .. }
            | Stmt::For { span, .. }
            | Stmt::While { span, .. }
            | Stmt::Return(_, span)
            | Stmt::Break(span)
            | Stmt::Continue(span) => *span,
            Stmt::Block(b) => b.span,
            Stmt::Expr(e) => e.span,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    ElMul,
    ElDiv,
    Mod,
    Pow,
}

impl BinOp {
    pub fn symbol(self) -> &'static str {
        match self {
            BinOp::Or => "||",
            BinOp::And => "&&",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::ElMul => ".*",
            BinOp::ElDiv => "./",
            BinOp::Mod => "%",
            BinOp::Pow => "^",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExprKind {
    Int(i64),
    Real(f64),
    /// `"name"` (E3): only a statistic's name, in `stat()` and `@adapt`.
    Str(String),
    Var(String),
    /// `f(a, b)`, or `f(a | b, c)` with `conditional = true` (Stan's
    /// density-call syntax; the bar is a separator like a comma).
    Call {
        name: String,
        args: Vec<Expr>,
        conditional: bool,
    },
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Unary(UnOp, Box<Expr>),
    Index(Box<Expr>, Vec<Expr>),
    /// `t.1` (1-based, as in Stan).
    TupleIndex(Box<Expr>, usize),
    /// `(a, b, ...)`, two or more elements.
    Tuple(Vec<Expr>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}
