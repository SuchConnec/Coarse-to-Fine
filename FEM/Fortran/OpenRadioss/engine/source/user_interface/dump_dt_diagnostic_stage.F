      SUBROUTINE DUMP_DT_DIAGNOSTIC_STAGE(NUMNOD,NCYCLE,TT,DT2,
     .                                    STAGE,NELTS,ITYPTS,
     .                                    MS,STIFN,A)
C-------------------------------------------------------------------
C     Optional diagnostic hook for coarse/fine force-correction tests.
C
C     Active only when file dt_diagnostics.on exists in the run
C     directory. It does not modify nodal state, force, or timestep.
C
C     Stages:
C       1 = before LIMIT_TARGET_TIME_STEP
C       2 = after  LIMIT_TARGET_TIME_STEP
C       3 = before CORRECT
C       4 = after  CORRECT, before ACCELE
C-------------------------------------------------------------------
#include      "implicit_f.inc"

      INTEGER NUMNOD,NCYCLE,STAGE,NELTS,ITYPTS
      my_real TT,DT2
      my_real MS(*),STIFN(*),A(3,*)

      INTEGER N,IOS,NODE_F,NODE_ACC,NODE_STIF,NODE_RATIO
      my_real FX,FY,FZ,FNORM,ANORM,SK,RATIO
      my_real MAXF,MAXACC,MAXSTIF,MAXRATIO
      LOGICAL ACTIVE

      LOGICAL INIT_DONE
      SAVE INIT_DONE
      DATA INIT_DONE /.FALSE./

      INQUIRE(FILE='dt_diagnostics.on',EXIST=ACTIVE)
      IF (.NOT.ACTIVE) RETURN

      MAXF = 0.0D0
      MAXACC = 0.0D0
      MAXSTIF = 0.0D0
      MAXRATIO = 0.0D0
      NODE_F = 0
      NODE_ACC = 0
      NODE_STIF = 0
      NODE_RATIO = 0

      DO N=1,NUMNOD
        FX = A(1,N)
        FY = A(2,N)
        FZ = A(3,N)
        FNORM = SQRT(FX*FX + FY*FY + FZ*FZ)
        IF (FNORM.GT.MAXF) THEN
          MAXF = FNORM
          NODE_F = N
        ENDIF

        IF (MS(N).GT.0.0D0) THEN
          ANORM = FNORM / MS(N)
        ELSE
          ANORM = 0.0D0
        ENDIF
        IF (ANORM.GT.MAXACC) THEN
          MAXACC = ANORM
          NODE_ACC = N
        ENDIF

        SK = ABS(STIFN(N))
        IF (SK.GT.MAXSTIF) THEN
          MAXSTIF = SK
          NODE_STIF = N
        ENDIF

        IF (MS(N).GT.0.0D0) THEN
          RATIO = SK / MS(N)
        ELSE
          RATIO = 0.0D0
        ENDIF
        IF (RATIO.GT.MAXRATIO) THEN
          MAXRATIO = RATIO
          NODE_RATIO = N
        ENDIF
      ENDDO

      IF (.NOT.INIT_DONE) THEN
        OPEN(992,FILE='dt_diagnostics.txt',STATUS='REPLACE',
     .       IOSTAT=IOS)
        IF (IOS.NE.0) RETURN
        WRITE(992,'(A)') '# stage: 1=pre_limit 2=post_limit '//
     .                   '3=pre_correct 4=post_correct'
        WRITE(992,'(A)') '# cycle time stage dt2 nelts itypts '//
     .                   'max_force node_force max_force_over_mass '//
     .                   'node_force_over_mass max_stifn node_stifn '//
     .                   'max_stifn_over_mass node_stifn_over_mass'
        INIT_DONE = .TRUE.
      ELSE
        OPEN(992,FILE='dt_diagnostics.txt',STATUS='OLD',
     .       POSITION='APPEND',IOSTAT=IOS)
        IF (IOS.NE.0) RETURN
      ENDIF

      WRITE(992,900) NCYCLE,TT,STAGE,DT2,NELTS,ITYPTS,
     .               MAXF,NODE_F,MAXACC,NODE_ACC,
     .               MAXSTIF,NODE_STIF,MAXRATIO,NODE_RATIO
      CLOSE(992)

 900  FORMAT(I10,1X,E24.16,1X,I3,1X,E24.16,1X,I10,1X,I5,
     .       1X,E16.8,1X,I10,1X,E16.8,1X,I10,
     .       1X,E16.8,1X,I10,1X,E16.8,1X,I10)

      RETURN
      END

      SUBROUTINE DUMP_DTNODA_PICK(NCYCLE,TT,BRANCH,NODFT,NODLT,
     .                            NODE,ITAB_NODE,DT_PICK,DT2_IN,
     .                            MSN,STIFN_N,DTNOD,DTMIN,DTFAC,
     .                            IDTMIN,NELTST,ITYPTST)
C-------------------------------------------------------------------
C     Optional diagnostic hook inside DTNODA, before STIFN is reset.
C
C     Active only when file dtnoda_diagnostics.on exists in the run
C     directory. It records the nodal candidate that actually reduces
C     the mechanical nodal stable time step.
C-------------------------------------------------------------------
#include      "implicit_f.inc"

      INTEGER NCYCLE,BRANCH,NODFT,NODLT,NODE,ITAB_NODE
      INTEGER IDTMIN,NELTST,ITYPTST,IOS
      my_real TT,DT_PICK,DT2_IN,MSN,STIFN_N,DTNOD,DTMIN,DTFAC
      my_real STIF_OVER_M,DTRATIO
      LOGICAL ACTIVE

      LOGICAL INIT_DONE
      SAVE INIT_DONE
      DATA INIT_DONE /.FALSE./

      INQUIRE(FILE='dtnoda_diagnostics.on',EXIST=ACTIVE)
      IF (.NOT.ACTIVE) RETURN

      IF (MSN.GT.0.0D0) THEN
        STIF_OVER_M = STIFN_N / MSN
      ELSE
        STIF_OVER_M = 0.0D0
      ENDIF

      IF (DT2_IN.GT.0.0D0) THEN
        DTRATIO = DT_PICK / DT2_IN
      ELSE
        DTRATIO = 0.0D0
      ENDIF

      IF (.NOT.INIT_DONE) THEN
        OPEN(993,FILE='dtnoda_diagnostics.txt',STATUS='REPLACE',
     .       IOSTAT=IOS)
        IF (IOS.NE.0) RETURN
        WRITE(993,'(A)') '# branch: 1=mechanical_nodadt '//
     .                   '2=i7kglo_mechanical'
        WRITE(993,'(A)') '# cycle time branch nodft nodlt node '//
     .                   'itab_node dtn dt2_in dt_ratio ms stifn '//
     .                   'stifn_over_ms dtnod dtmin dtfac idtmin '//
     .                   'nelts itypts'
        INIT_DONE = .TRUE.
      ELSE
        OPEN(993,FILE='dtnoda_diagnostics.txt',STATUS='OLD',
     .       POSITION='APPEND',IOSTAT=IOS)
        IF (IOS.NE.0) RETURN
      ENDIF

      WRITE(993,900) NCYCLE,TT,BRANCH,NODFT,NODLT,NODE,ITAB_NODE,
     .               DT_PICK,DT2_IN,DTRATIO,MSN,STIFN_N,STIF_OVER_M,
     .               DTNOD,DTMIN,DTFAC,IDTMIN,NELTST,ITYPTST
      CLOSE(993)

 900  FORMAT(I10,1X,E24.16,1X,I3,1X,I10,1X,I10,1X,I10,1X,I10,
     .       1X,E16.8,1X,E16.8,1X,E16.8,1X,E16.8,1X,E16.8,
     .       1X,E16.8,1X,E16.8,1X,E16.8,1X,E16.8,1X,I5,
     .       1X,I10,1X,I5)

      RETURN
      END

      SUBROUTINE DUMP_TYPE7_STIFFNESS_DIAG(NCYCLE,TT,NOINT,
     .     LOCAL_I,SLAVE_NODE,M1,M2,M3,M4,
     .     KS1,K11,K21,K31,K41,CS1,C11,C21,C31,C41,
     .     H11,H21,H31,H41)
C-------------------------------------------------------------------
C     Optional diagnostic hook for TYPE7 nodal stiffness assembly.
C
C     Active only when file type7_stiffness_diagnostics.on exists in
C     the run directory. If type7_stiffness_nodes.txt exists, only
C     those external node ids are written; otherwise all nonzero local
C     TYPE7 stiffness contributions are written.
C
C     role:
C       0 = secondary/slave node, 1..4 = main segment nodes.
C-------------------------------------------------------------------
#include      "implicit_f.inc"

      INTEGER NCYCLE,NOINT,LOCAL_I,SLAVE_NODE,M1,M2,M3,M4
      INTEGER IOS,IOS2,IW,IR,NID,ROLE,NODE_ID
      my_real TT,KS1,K11,K21,K31,K41,CS1,C11,C21,C31,C41
      my_real H11,H21,H31,H41,KVAL,CVAL,HVAL
      INTEGER NODES(5),ROLES(5)
      my_real KVALS(5),CVALS(5),HVALS(5)
      LOGICAL ACTIVE,ACTIVE_CHECKED,INIT_DONE,CFG_EXISTS
      LOGICAL WATCH_ALL,DO_WRITE
      CHARACTER*512 LINE,BUF

      INTEGER NWATCH,WATCH(1024)
      SAVE ACTIVE,ACTIVE_CHECKED,INIT_DONE,WATCH_ALL,NWATCH,WATCH
      DATA ACTIVE /.FALSE./
      DATA ACTIVE_CHECKED /.FALSE./
      DATA INIT_DONE /.FALSE./
      DATA WATCH_ALL /.TRUE./
      DATA NWATCH /0/

      IF (.NOT.ACTIVE_CHECKED) THEN
!$OMP CRITICAL(TYPE7_STIFFNESS_DIAG_INIT)
        IF (.NOT.ACTIVE_CHECKED) THEN
          INQUIRE(FILE='type7_stiffness_diagnostics.on',
     .            EXIST=ACTIVE)
          IF (ACTIVE) THEN
            INQUIRE(FILE='type7_stiffness_nodes.txt',
     .              EXIST=CFG_EXISTS)
            WATCH_ALL = .TRUE.
            NWATCH = 0
            IF (CFG_EXISTS) THEN
              WATCH_ALL = .FALSE.
              OPEN(996,FILE='type7_stiffness_nodes.txt',
     .             STATUS='OLD',IOSTAT=IOS)
              IF (IOS.EQ.0) THEN
 100            CONTINUE
                READ(996,'(A)',IOSTAT=IOS) LINE
                IF (IOS.NE.0) GOTO 110
                BUF = ADJUSTL(LINE)
                IF (LEN_TRIM(BUF).EQ.0) GOTO 100
                IF (BUF(1:1).EQ.'#') GOTO 100
                READ(BUF,*,IOSTAT=IOS2) NID
                IF (IOS2.EQ.0 .AND. NWATCH.LT.1024) THEN
                  NWATCH = NWATCH + 1
                  WATCH(NWATCH) = NID
                ENDIF
                GOTO 100
 110            CONTINUE
                CLOSE(996)
              ENDIF
              IF (NWATCH.LE.0) WATCH_ALL = .TRUE.
            ENDIF
          ENDIF
          ACTIVE_CHECKED = .TRUE.
        ENDIF
!$OMP END CRITICAL(TYPE7_STIFFNESS_DIAG_INIT)
      ENDIF
      IF (.NOT.ACTIVE) RETURN

      NODES(1) = SLAVE_NODE
      NODES(2) = M1
      NODES(3) = M2
      NODES(4) = M3
      NODES(5) = M4
      ROLES(1) = 0
      ROLES(2) = 1
      ROLES(3) = 2
      ROLES(4) = 3
      ROLES(5) = 4
      KVALS(1) = KS1
      KVALS(2) = K11
      KVALS(3) = K21
      KVALS(4) = K31
      KVALS(5) = K41
      CVALS(1) = CS1
      CVALS(2) = C11
      CVALS(3) = C21
      CVALS(4) = C31
      CVALS(5) = C41
      HVALS(1) = 1.0D0
      HVALS(2) = H11
      HVALS(3) = H21
      HVALS(4) = H31
      HVALS(5) = H41

      DO IR=1,5
        ROLE = ROLES(IR)
        NODE_ID = NODES(IR)
        KVAL = KVALS(IR)
        CVAL = CVALS(IR)
        HVAL = HVALS(IR)
        IF (ABS(KVAL).LE.0.0D0 .AND. ABS(CVAL).LE.0.0D0) GOTO 200

        DO_WRITE = WATCH_ALL
        IF (.NOT.WATCH_ALL) THEN
          DO IW=1,NWATCH
            IF (NODE_ID.EQ.WATCH(IW)) THEN
              DO_WRITE = .TRUE.
              GOTO 150
            ENDIF
          ENDDO
 150      CONTINUE
        ENDIF
        IF (.NOT.DO_WRITE) GOTO 200

!$OMP CRITICAL(TYPE7_STIFFNESS_DIAG_OUT)
        IF (.NOT.INIT_DONE) THEN
          OPEN(997,FILE='type7_stiffness_diagnostics.txt',
     .         STATUS='REPLACE',IOSTAT=IOS)
          IF (IOS.NE.0) GOTO 180
          WRITE(997,'(A)') '# role: 0=slave 1..4=main nodes'
          WRITE(997,'(A)') '# cycle time interface local_i role '//
     .                     'node_id slave_node main1 main2 main3 '//
     .                     'main4 k_contrib c_contrib h_weight '//
     .                     'ks k1 k2 k3 k4 cs c1 c2 c3 c4'
          INIT_DONE = .TRUE.
        ELSE
          OPEN(997,FILE='type7_stiffness_diagnostics.txt',
     .         STATUS='OLD',POSITION='APPEND',IOSTAT=IOS)
          IF (IOS.NE.0) GOTO 180
        ENDIF

        WRITE(997,900) NCYCLE,TT,NOINT,LOCAL_I,ROLE,NODE_ID,
     .                 SLAVE_NODE,M1,M2,M3,M4,KVAL,CVAL,HVAL,
     .                 KS1,K11,K21,K31,K41,CS1,C11,C21,C31,C41
        CLOSE(997)

 180    CONTINUE
!$OMP END CRITICAL(TYPE7_STIFFNESS_DIAG_OUT)

 200    CONTINUE
      ENDDO

 900  FORMAT(I10,1X,E25.16E3,9(1X,I10),13(1X,E25.16E3))

      RETURN
      END
      SUBROUTINE DUMP_TYPE7_CONTACT_DIAG(NCYCLE,TT,STAGE,NOINT,
     .     LOCAL_I,CONTACT_INDEX,SLAVE_NODE,M1,M2,M3,M4,
     .     GAPV1,PENE1,DIST1,VN1,STIF1,FNI1,FT11,FT21,
     .     RDIST1,DTMI1,DT2T,H11,H21,H31,H41,MSI1)
C-------------------------------------------------------------------
C     Optional diagnostic hook for TYPE7 interface contacts.
C
C     Active only when file type7_contact_diagnostics.on exists in the
C     run directory. It records suspicious contact candidates: large
C     local force, very small interface timestep, or nearly exhausted
C     contact gap. DIST1 is the distance actually used by the caller;
C     DIST_RAW is recomputed here as GAPV-PENE for comparison.
C
C     Stages:
C       1 = gap/closing-velocity timestep candidate
C       2 = penalty stiffness/force timestep candidate
C       3 = contact force candidate before nodal assembly
C-------------------------------------------------------------------
#include      "implicit_f.inc"

      INTEGER NCYCLE,STAGE,NOINT,LOCAL_I,CONTACT_INDEX
      INTEGER SLAVE_NODE,M1,M2,M3,M4,IOS,REG_FLAG
      my_real TT,GAPV1,PENE1,DIST1,VN1,STIF1,FNI1
      my_real FT11,FT21,RDIST1,DTMI1,DT2T,H11,H21,H31,H41,MSI1
      my_real FNORM,DIST_RAW,DIST_USED,GAP_RATIO_RAW
      my_real GAP_RATIO_USED,TYPE7_DIST_REG
      LOGICAL ACTIVE,ACTIVE_CHECKED,DO_WRITE
      LOGICAL INIT_DONE

      SAVE ACTIVE,ACTIVE_CHECKED
      SAVE INIT_DONE
      DATA ACTIVE /.FALSE./
      DATA ACTIVE_CHECKED /.FALSE./
      DATA INIT_DONE /.FALSE./

      IF (.NOT.ACTIVE_CHECKED) THEN
!$OMP CRITICAL(TYPE7_CONTACT_DIAG_INIT)
        IF (.NOT.ACTIVE_CHECKED) THEN
          INQUIRE(FILE='type7_contact_diagnostics.on',EXIST=ACTIVE)
          ACTIVE_CHECKED = .TRUE.
        ENDIF
!$OMP END CRITICAL(TYPE7_CONTACT_DIAG_INIT)
      ENDIF
      IF (.NOT.ACTIVE) RETURN

      FNORM = SQRT(FNI1*FNI1 + FT11*FT11 + FT21*FT21)
      DIST_RAW = GAPV1 - PENE1
      DIST_USED = TYPE7_DIST_REG(GAPV1,PENE1,VN1,REG_FLAG)
      IF (DIST1.GT.DIST_USED) DIST_USED = DIST1

      IF (ABS(GAPV1).GT.1.0D-30) THEN
        GAP_RATIO_RAW = DIST_RAW / ABS(GAPV1)
        GAP_RATIO_USED = DIST_USED / ABS(GAPV1)
      ELSE
        GAP_RATIO_RAW = 0.0D0
        GAP_RATIO_USED = 0.0D0
      ENDIF

      DO_WRITE = .FALSE.
      IF (FNORM.GT.1.0D8) DO_WRITE = .TRUE.
      IF (RDIST1.GT.0.0D0.AND.RDIST1.LT.1.0D-8) DO_WRITE = .TRUE.
      IF (DTMI1.GT.0.0D0.AND.DTMI1.LT.1.0D-8) DO_WRITE = .TRUE.
      IF (PENE1.GT.0.0D0.AND.ABS(GAP_RATIO_RAW).LT.1.0D-4)
     .  DO_WRITE = .TRUE.
      IF (REG_FLAG.NE.0) DO_WRITE = .TRUE.
      IF (.NOT.DO_WRITE) RETURN

!$OMP CRITICAL(TYPE7_CONTACT_DIAG_OUT)
      IF (.NOT.INIT_DONE) THEN
        OPEN(994,FILE='type7_contact_diagnostics.txt',
     .       STATUS='REPLACE',IOSTAT=IOS)
        IF (IOS.NE.0) GOTO 100
        WRITE(994,'(A)') '# stage: 1=gap_velocity_dt '//
     .                   '2=penalty_dt_force '//
     .                   '3=contact_force'
        WRITE(994,'(A)') '# cycle time stage interface local_i '//
     .                   'contact_index slave_node main1 main2 '//
     .                   'main3 main4 regularized gapv pene '//
     .                   'dist_raw dist_used gap_ratio_raw '//
     .                   'gap_ratio_used vn stif fni ft1 ft2 '//
     .                   'force_norm rdist dtmi dt2t h1 h2 h3 h4 msi'
        INIT_DONE = .TRUE.
      ELSE
        OPEN(994,FILE='type7_contact_diagnostics.txt',
     .       STATUS='OLD',POSITION='APPEND',IOSTAT=IOS)
        IF (IOS.NE.0) GOTO 100
      ENDIF

      WRITE(994,900) NCYCLE,TT,STAGE,NOINT,LOCAL_I,CONTACT_INDEX,
     .               SLAVE_NODE,M1,M2,M3,M4,REG_FLAG,GAPV1,PENE1,
     .               DIST_RAW,DIST_USED,GAP_RATIO_RAW,GAP_RATIO_USED,
     .               VN1,STIF1,FNI1,FT11,FT21,FNORM,RDIST1,DTMI1,
     .               DT2T,H11,H21,H31,H41,MSI1
      CLOSE(994)

 100  CONTINUE
!$OMP END CRITICAL(TYPE7_CONTACT_DIAG_OUT)

 900  FORMAT(I10,1X,E25.16E3,10(1X,I10),20(1X,E25.16E3))

      RETURN
      END

      my_real FUNCTION TYPE7_DIST_REG(GAPV1,PENE1,VN1,REG_FLAG)
C-------------------------------------------------------------------
C     Optional regularized distance for TYPE7 contact denominators.
C
C     Active only when type7_contact_regularization.on exists in the
C     run directory. Defaults are alpha=1.0e-4 and dt_floor=0.0.
C     If type7_contact_regularization.txt exists, line 1 overrides
C     alpha and line 2 overrides dt_floor.
C-------------------------------------------------------------------
#include      "implicit_f.inc"

      my_real GAPV1,PENE1,VN1
      INTEGER REG_FLAG,IOS
      my_real DIST_RAW,GAP_FLOOR,ALPHA,DT_FLOOR
      LOGICAL ACTIVE,ACTIVE_CHECKED,CFG_EXISTS
      LOGICAL CF_ACTIVE
      my_real CF_ALPHA,CF_ZETA


      SAVE ACTIVE,ACTIVE_CHECKED,ALPHA,DT_FLOOR
      DATA ACTIVE /.FALSE./
      DATA ACTIVE_CHECKED /.FALSE./
      DATA ALPHA /1.0D-4/
      DATA DT_FLOOR /0.0D0/

      IF (.NOT.ACTIVE_CHECKED) THEN
!$OMP CRITICAL(TYPE7_CONTACT_REG_INIT)
        IF (.NOT.ACTIVE_CHECKED) THEN
          INQUIRE(FILE='type7_contact_regularization.on',EXIST=ACTIVE)
          INQUIRE(FILE='type7_contact_regularization.txt',
     .            EXIST=CFG_EXISTS)
          IF (CFG_EXISTS) THEN
            OPEN(995,FILE='type7_contact_regularization.txt',
     .           STATUS='OLD',IOSTAT=IOS)
            IF (IOS.EQ.0) THEN
              READ(995,*,IOSTAT=IOS) ALPHA
              IF (IOS.NE.0) ALPHA = 1.0D-4
              READ(995,*,IOSTAT=IOS) DT_FLOOR
              IF (IOS.NE.0) DT_FLOOR = 0.0D0
              CLOSE(995)
            ENDIF
          ENDIF
          ACTIVE_CHECKED = .TRUE.
        ENDIF
!$OMP END CRITICAL(TYPE7_CONTACT_REG_INIT)
      ENDIF

      REG_FLAG = 0
      DIST_RAW = GAPV1 - PENE1
      TYPE7_DIST_REG = DIST_RAW
      CALL CF_CONTACT_CONFIG(CF_ACTIVE,CF_ALPHA,CF_ZETA)
      IF (CF_ACTIVE) THEN
C       Finite-contact motion resolution, not a no-crossing barrier.
        GAP_FLOOR=CF_ALPHA*MAX(ABS(GAPV1),1.0D-30)
        TYPE7_DIST_REG=MAX(DIST_RAW,GAP_FLOOR)
        IF (DIST_RAW.LT.GAP_FLOOR) REG_FLAG=1
        RETURN
      ENDIF
      IF (.NOT.ACTIVE) RETURN

      GAP_FLOOR = ABS(ALPHA) * MAX(ABS(GAPV1),1.0D-30)
      GAP_FLOOR = MAX(GAP_FLOOR,2.0D0*ABS(VN1)*ABS(DT_FLOOR))
      IF (DIST_RAW.LT.GAP_FLOOR) THEN
        TYPE7_DIST_REG = GAP_FLOOR
        REG_FLAG = 1
      ENDIF

      RETURN
      END


      SUBROUTINE AUDIT_TYPE7_PAIR(NCYCLE,TT,NOINT,NI,
     .     M1,M2,M3,M4,GAP,PENE,DIST,VN,STIF,FNI,
     .     NX,NY,NZ,H1,H2,H3,H4)
#include "implicit_f.inc"
      INTEGER NCYCLE,NOINT,NI,M1,M2,M3,M4,IOS
      my_real TT,GAP,PENE,DIST,VN,STIF,FNI,NX,NY,NZ,H1,H2,H3,H4
      LOGICAL ACTIVE,CHECKED
      SAVE ACTIVE,CHECKED
      DATA CHECKED /.FALSE./
      DATA ACTIVE /.FALSE./
      IF (.NOT.CHECKED) THEN
        INQUIRE(FILE='type7_pair_audit.on',EXIST=ACTIVE)
        CHECKED=.TRUE.
      ENDIF
      IF (.NOT.ACTIVE) RETURN
      IF (TT.LT.4.30D-4.OR.TT.GT.4.45D-4) RETURN
! CRITICAL(TYPE7_PAIR_AUDIT)
      OPEN(986,FILE='type7_pair_audit.txt',STATUS='UNKNOWN',
     .     POSITION='APPEND',IOSTAT=IOS)
      IF (IOS.EQ.0) THEN
        WRITE(986,*) NCYCLE,TT,NOINT,NI,M1,M2,M3,M4,
     .    GAP,PENE,DIST,VN,STIF,FNI,NX,NY,NZ,H1,H2,H3,H4
        CLOSE(986)
      ENDIF
! END CRITICAL(TYPE7_PAIR_AUDIT)
      END


      SUBROUTINE CF_CONTACT_CONFIG(ACTIVE,ALPHA,ZETA)
#include "implicit_f.inc"
      LOGICAL ACTIVE,CHECKED,ENABLED,EXISTS
      my_real ALPHA,ZETA,A0,Z0
      INTEGER IOS
      SAVE CHECKED,ENABLED,A0,Z0
      DATA CHECKED /.FALSE./
      DATA ENABLED /.FALSE./
      DATA A0 /0.2D0/
      DATA Z0 /0.05D0/
      IF (.NOT.CHECKED) THEN
!$OMP CRITICAL(CF_CONTACT_CONFIG_INIT)
        IF (.NOT.CHECKED) THEN
          INQUIRE(FILE='type7_c1_contact.on',EXIST=ENABLED)
          IF (ENABLED) THEN
            INQUIRE(FILE='type7_c1_contact.txt',EXIST=EXISTS)
            IF (EXISTS) THEN
              OPEN(985,FILE='type7_c1_contact.txt',STATUS='OLD',
     .             IOSTAT=IOS)
              IF (IOS.NE.0) STOP 'CF: cannot read C1 contact config'
              READ(985,*,IOSTAT=IOS) A0
              IF (IOS.NE.0) STOP 'CF: bad C1 alpha'
              READ(985,*,IOSTAT=IOS) Z0
              IF (IOS.NE.0) STOP 'CF: bad C1 damping'
              CLOSE(985)
            ENDIF
            IF (A0.LE.0.OR.A0.GE.1.OR.Z0.LT.0)
     .        STOP 'CF: invalid C1 contact parameters'
          ENDIF
          CHECKED=.TRUE.
        ENDIF
!$OMP END CRITICAL(CF_CONTACT_CONFIG_INIT)
      ENDIF
      ACTIVE=ENABLED
      ALPHA=A0
      ZETA=Z0
      END

      SUBROUTINE CF_CONTACT_LAW(K0,G,P,ALPHA,F,K,U)
C     Non-tied elastic force with C1 linear continuation and its energy.
#include "implicit_f.inc"
      my_real K0,G,P,ALPHA,F,K,U,PC,DP,Z,FC,UC
      F=0
      K=0
      U=0
      IF (K0.LE.0.OR.P.LE.0) RETURN
      IF (G.LE.0.OR.ALPHA.LE.0.OR.ALPHA.GE.1)
     .  STOP 'CF: invalid contact law arguments'
      PC=(1-ALPHA)*G
      IF (P.LE.PC) THEN
        Z=(G-P)/G
        F=K0*P/Z
        K=K0/(Z*Z)
        U=K0*G*G*(Z-1-LOG(Z))
      ELSE
        DP=P-PC
        K=K0/(ALPHA*ALPHA)
        FC=K0*PC/ALPHA
        UC=K0*G*G*(ALPHA-1-LOG(ALPHA))
        F=FC+K*DP
        U=UC+FC*DP+0.5D0*K*DP*DP
      ENDIF
      END
